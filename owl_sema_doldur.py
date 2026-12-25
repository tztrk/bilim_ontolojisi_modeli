# owl_sema_doldur.py - Şemayı yayın, yazar, kurum, dergi ve konu bireyleriyle doldurur (9. adım).

import os
import re
from typing import Dict, List, Optional, Set, Any, Tuple

from rdflib import Graph, URIRef, Literal, Namespace
from rdflib.namespace import RDF, RDFS, OWL, XSD, SKOS
from tqdm import tqdm

from config import FILE_PATHS, ONTOLOGY_CONFIG
from utils import (
    logger, load_json_file, to_uri_safe,
    validate_required_fields, save_json_file, save_run_manifest,
    parse_institution_hierarchy,
)

FOAF_NAME = URIRef("http://xmlns.com/foaf/0.1/name")

ALLOWED_INSTITUTION_SUBTYPES: Set[str] = {
    "Universite",
    "ArastirmaMerkezi",
    "Hastane",
    "Dernek",
    "KamuKurumu",
    "MeslekYuksekokulu",
}


PUBLICATION_TYPE_MAP: Dict[str, str] = {
    "araştırma makalesi": "ArastirmaMakalesi",
    "arastirma makalesi": "ArastirmaMakalesi",
    "araştırma makaleleri": "ArastirmaMakalesi",
    "arastirma makaleleri": "ArastirmaMakalesi",
    "research article": "ArastirmaMakalesi",
    "derleme": "DerlemeMakale",
    "derleme makale": "DerlemeMakale",
    "derleme makalesi": "DerlemeMakale",
    "review": "DerlemeMakale",
    "review article": "DerlemeMakale",
    "editöre mektup": "EditoreMektup",
    "editore mektup": "EditoreMektup",
    "okuyucu mektupları": "EditoreMektup",
    "okuyucu mektuplari": "EditoreMektup",
    "letter to the editor": "EditoreMektup",
    "kitap i̇ncelemesi": "KitapIncelemesi",
    "kitap incelemesi": "KitapIncelemesi",
    "book review": "KitapIncelemesi",
    "tanıtım-değerlendirme": "KitapIncelemesi",
    "tanitim-degerlendirme": "KitapIncelemesi",
    "tanıtım & eleştiri": "KitapIncelemesi",
    "tanitim & elestiri": "KitapIncelemesi",
    "editoryal": "Editoryal",
    "editorial": "Editoryal",
    "editörden": "Editoryal",
    "editorden": "Editoryal",

}


_MYO_ABBR_RE = re.compile(r"(?<!\w)(?:m\.y\.o\.?|myo)(?!\w)", re.IGNORECASE)
_INSTITUTION_NAME_FIELDS: Tuple[str, ...] = (
    "ana_kurum", "normalize_ad", "fakulte", "enstitu", "myo", "bolum",
)


def _expand_myo_abbreviation(name: Any) -> Any:
    """'MYO' kısaltmasını 'Meslek Yüksekokulu' olarak açar."""
    if not isinstance(name, str):
        return name
    return _MYO_ABBR_RE.sub("Meslek Yüksekokulu", name)


_YEAR_RE = re.compile(r"^\d{4}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


def _year_literal(raw: Any, field: str, owner: Any) -> Optional[Literal]:
    """Dört haneli yılı xsd:integer değerine çevirir; geçersizse None döndürür."""
    value = str(raw or "").strip()
    if _YEAR_RE.match(value):
        return Literal(int(value), datatype=XSD.integer)
    logger.warning(f"{field} 4 haneli yıl değil, yazılmadı ({owner}): {raw!r}")
    return None


def _datetime_literal(raw: Any, field: str, owner: Any) -> Optional[Literal]:
    """YYYY-AA-GG tarihini xsd:dateTime değerine çevirir; geçersizse None döndürür."""
    value = str(raw or "").strip()
    if _DATE_RE.match(value):
        return Literal(f"{value}T00:00:00", datatype=XSD.dateTime)
    if _DATETIME_RE.match(value):
        return Literal(value, datatype=XSD.dateTime)
    logger.warning(f"{field} YYYY-MM-DD biçiminde değil, yazılmadı ({owner}): {raw!r}")
    return None


def _normalize_pub_type(raw: Any) -> Optional[str]:
    """Serbest metin yayın türünü ontolojideki alt sınıf adına eşler."""
    if not raw or not isinstance(raw, str):
        return None
    key = raw.strip().lower()
    return PUBLICATION_TYPE_MAP.get(key)


class OntologyPopulator:
    """Şemayı yayın, yazar, kurum, dergi ve konu bireyleriyle doldurur."""

    def __init__(self) -> None:
        """Grafı, ad alanlarını ve sayaçları hazırlar."""
        self.namespace = Namespace(ONTOLOGY_CONFIG['namespace'])
        self.graph = Graph()

        self.created_individuals: Dict[str, Set[URIRef]] = {
            "publications": set(),
            "authors": set(),
            "authorships": set(),
            "institutions": set(),
            "journals": set(),
            "journal_issues": set(),
            "topics": set(),
        }

        self.concept_scheme_uri: URIRef = self.namespace["KonuSemasi"]

        self.publication_subtype_counts: Dict[str, int] = {}

        self.article_topics: List[Dict[str, Any]] = []
        self.topic_provenance: Dict[str, Dict[str, Any]] = {}
        self.derived_new_labels: Set[str] = set()

        self.label_variants: Dict[str, List[Dict[str, str]]] = {}
        self.variant_rule_descriptions: Dict[str, str] = {}
        self.label_remap: Dict[str, str] = {}


    def get_topic_uri(self, label: str) -> Optional[URIRef]:
        """Konu etiketi için URI döndürür."""
        if not isinstance(label, str):
            return None
        safe = to_uri_safe(label)
        if not safe:
            return None
        return self.namespace[f"Konu_{safe}"]

    def _publication_uri(self, makale_id: str) -> URIRef:
        """Yayın bireyinin URI'sini döndürür."""
        return self.namespace[f"Yayin_{makale_id}"]

    def _journal_issue_uri(
        self, dergi_safe: str, cilt: str, sayi: str, yil: str
    ) -> URIRef:
        """Dergi sayısı bireyinin URI'sini döndürür."""
        cilt_part = (cilt or "X").strip().replace(" ", "_") or "X"
        sayi_part = (sayi or "X").strip().replace(" ", "_") or "X"
        yil_part = (yil or "X").strip().replace(" ", "_") or "X"
        return self.namespace[
            f"DergiSayisi_{dergi_safe}_{cilt_part}_{sayi_part}_{yil_part}"
        ]


    def load_schema(self) -> bool:
        """owl_sema_olustur.py'nin ürettiği şema dosyasını yükler."""
        try:
            self.graph.parse(
                FILE_PATHS['schema_file'],
                format=ONTOLOGY_CONFIG['format'],
            )
            self.graph.bind("ao", self.namespace)
            self.graph.bind("skos", SKOS)
            self.graph.bind("owl", OWL)
            self.graph.bind("rdfs", RDFS)
            self.graph.bind("xsd", XSD)
            logger.info(f"Loaded schema with {len(self.graph)} triples")
            return True
        except Exception as e:
            logger.error(f"Failed to load schema: {e}")
            return False

    def load_data(self) -> Tuple[Optional[List[Dict]], Optional[Dict]]:
        """Birleştirilmiş veri setini ve konu ilişkilerini yükler."""
        main_data = load_json_file(FILE_PATHS['final_dataset'])
        topic_data = load_json_file(FILE_PATHS['ontology_data'])

        if not main_data:
            logger.error("Failed to load main data")
            return None, None
        if not topic_data:
            logger.error("Failed to load topic data")
            return None, None

        try:
            self.article_topics = load_json_file(FILE_PATHS['article_topics']) or []
            if self.article_topics:
                logger.info(
                    f"Loaded {len(self.article_topics)} article-topic records "
                    "for provenance (evidence)."
                )
            else:
                logger.warning(
                    "article_topics provenance kaynağı boş/yok; konu editorialNote "
                    "kayıtları yalnız gerekçe + kaynak aşama içerecek."
                )
        except Exception as e:
            self.article_topics = []
            logger.warning(f"article_topics yüklenemedi (provenance kısıtlı): {e}")

        self._load_label_variants(topic_data)

        logger.info(
            f"Loaded {len(main_data)} publications and "
            f"{len(topic_data.get('labels', []))} topic labels"
        )
        return main_data, topic_data

    def _load_label_variants(self, topic_data: Dict) -> None:
        """Yazımsal ve anlamsal varyant eşlemelerini (varsa) yükler."""
        path = FILE_PATHS.get('variant_mapping')
        data = load_json_file(path) if (path and os.path.exists(path)) else None
        mapping = dict((data or {}).get("mapping") or {})
        self.variant_rule_descriptions = dict(
            ((data or {}).get("metadata") or {}).get("rule_descriptions") or {}
        )
        sem_path = FILE_PATHS.get('semantic_synonyms')
        sem = load_json_file(sem_path) if (sem_path and os.path.exists(sem_path)) else None
        sem_mapping = (sem or {}).get("mapping") or {}
        if sem_mapping:
            self.variant_rule_descriptions.update(
                ((sem.get("metadata") or {}).get("rule_descriptions") or {})
            )
            for variant, rec in sem_mapping.items():
                preferred = (rec or {}).get("preferred")
                if not preferred or variant == preferred:
                    continue
                self.label_remap[variant] = preferred
                mapping.setdefault(variant, rec)
            for variant, rec in list(mapping.items()):
                pref = (rec or {}).get("preferred")
                if pref in self.label_remap and variant != self.label_remap[pref]:
                    mapping[variant] = {**rec, "preferred": self.label_remap[pref]}
            logger.info(f"Anlamsal eşanlamlılar (K6) yüklendi: {len(self.label_remap)} varyant.")
        if not mapping:
            return
        for variant, rec in sorted(mapping.items()):
            preferred = (rec or {}).get("preferred")
            safe = to_uri_safe(preferred) if preferred else None
            if not safe or variant == preferred:
                continue
            self.label_variants.setdefault(safe, []).append(
                {"label": variant, "rule": rec.get("rule", "")}
            )
        pool = {to_uri_safe(lbl) for lbl in topic_data.get("labels", []) or []}
        clashes = sorted(
            v for v in mapping
            if to_uri_safe(v) in pool and mapping[v].get("preferred") != v
        )
        logger.info(
            f"Yazımsal varyantlar yüklendi: {len(mapping)} varyant, "
            f"{len(self.label_variants)} kavram."
        )
        if clashes:
            logger.warning(
                f"{len(clashes)} varyant etiket, ilişki verisinde ayrı kavram olarak "
                f"hâlâ mevcut (altLabel ile çakışır): {clashes[:10]}"
            )


    def build_topic_provenance(self, topic_data: Dict) -> None:
        """Her konu etiketi için köken bilgisini (kaynak adım, bağlam, gerekçe) derler."""
        for lbl in topic_data.get("derived_new_labels", []) or []:
            safe = to_uri_safe(lbl)
            if safe:
                self.derived_new_labels.add(safe)

        prov: Dict[str, Dict[str, Any]] = {}

        def _slot(label: str) -> Optional[Dict[str, Any]]:
            """Etiketin köken kaydını döndürür; yoksa oluşturur."""
            safe = to_uri_safe(label)
            if not safe:
                return None
            if safe not in prov:
                prov[safe] = {
                    "label": label,
                    "evidence": [],
                    "rationales": [],
                    "from_publications": set(),
                }
            return prov[safe]

        for article in self.article_topics or []:
            if not isinstance(article, dict):
                continue
            art_id = str(article.get("article_id", "") or "")
            for topic in article.get("topics", []) or []:
                if not isinstance(topic, dict):
                    continue
                label = self._remap_label(topic.get("label"))
                evidence = (topic.get("evidence") or "").strip()
                if not label:
                    continue
                slot = _slot(label)
                if slot is None:
                    continue
                if evidence:
                    slot["evidence"].append({"text": evidence, "article_id": art_id})
                if art_id:
                    slot["from_publications"].add(art_id)

        for rel in topic_data.get("relationships", []) or []:
            if not isinstance(rel, dict):
                continue
            rtype = rel.get("type", "")
            src = rel.get("source", "")
            tgt = rel.get("target", "")
            rationale = (rel.get("rationale", "") or "").strip()
            origin = rel.get("origin", "")
            if not rationale:
                continue
            for endpoint, other in ((src, tgt), (tgt, src)):
                if not endpoint:
                    continue
                slot = _slot(endpoint)
                if slot is None:
                    continue
                slot["rationales"].append({
                    "text": rationale,
                    "type": rtype,
                    "with": other,
                    "origin": origin,
                })

        for safe, rec in prov.items():
            if safe in self.derived_new_labels:
                rec["source_stage"] = "llm_derived"
            elif rec["evidence"]:
                rec["source_stage"] = "extraction"
            else:
                rec["source_stage"] = "unknown"
            rec["from_publications"] = sorted(rec["from_publications"])

        self.topic_provenance = prov
        logger.info(
            f"Provenance derlendi: {len(prov)} etiket "
            f"({sum(1 for r in prov.values() if r['source_stage']=='extraction')} extraction, "
            f"{sum(1 for r in prov.values() if r['source_stage']=='llm_derived')} llm_derived, "
            f"{sum(1 for r in prov.values() if r['source_stage']=='unknown')} unknown)."
        )

    @staticmethod
    def _format_editorial_notes(rec: Dict[str, Any]) -> List[str]:
        """Köken kaydını skos:editorialNote satırlarına dönüştürür."""
        notes: List[str] = []

        stage = rec.get("source_stage", "unknown")
        stage_tr = {
            "extraction": "yayın metninden çıkarıldı (konu çıkarımı aşaması)",
            "llm_derived": (
                "LLM tarafından türetildi (associative_upper_concept; "
                "otomatik kabul, insan onayı beklemekte)"
            ),
            "unknown": "kaynak aşama belirlenemedi",
        }.get(stage, stage)
        pub_ids = rec.get("from_publications", [])
        pub_part = f" Kaynak yayın(lar): {', '.join(pub_ids)}." if pub_ids else ""
        notes.append(f"[kaynak] {stage_tr}.{pub_part}")

        ev = rec.get("evidence", [])
        for e in ev[:5]:
            txt = e.get("text", "").strip()
            aid = e.get("article_id", "")
            if txt:
                prefix = f"(yayın {aid}) " if aid else ""
                notes.append(f"[kanıt] {prefix}{txt}")

        rats = rec.get("rationales", [])
        for r in rats[:5]:
            txt = r.get("text", "").strip()
            rtype = r.get("type", "")
            other = r.get("with", "")
            origin = r.get("origin", "")
            if txt:
                origin_part = f" [{origin}]" if origin else ""
                notes.append(
                    f"[gerekçe:{rtype} ↔ '{other}']{origin_part} {txt}"
                )

        return notes

    def _ensure_concept_scheme(self) -> None:
        """Konu şemasını (skos:ConceptScheme) grafa bir kez ekler."""
        scheme_uri = self.concept_scheme_uri
        if (scheme_uri, RDF.type, SKOS.ConceptScheme) in self.graph:
            return
        self.graph.add((scheme_uri, RDF.type, SKOS.ConceptScheme))
        self.graph.add((scheme_uri, RDFS.label,
                        Literal("Türkçe Akademik Yayın Konu Şeması", lang="tr")))
        self.graph.add((scheme_uri, SKOS.prefLabel,
                        Literal("Türkçe Akademik Yayın Konu Şeması", lang="tr")))

    def _add_topic_individual(self, label: str, topic_uri: URIRef) -> None:
        """Tek bir konu bireyi oluşturur; zaten varsa yeniden eklemez."""
        if topic_uri in self.created_individuals["topics"]:
            return
        self._ensure_concept_scheme()
        self.graph.add((topic_uri, RDF.type, self.namespace.Konu))
        self.graph.add((topic_uri, RDF.type, SKOS.Concept))
        self.graph.add((topic_uri, RDFS.label, Literal(label, lang="tr")))
        self.graph.add((topic_uri, SKOS.prefLabel, Literal(label, lang="tr")))
        self.graph.add((topic_uri, SKOS.inScheme, self.concept_scheme_uri))

        safe = to_uri_safe(label)
        rec = self.topic_provenance.get(safe) if safe else None
        if rec:
            for note in self._format_editorial_notes(rec):
                self.graph.add((topic_uri, SKOS.editorialNote, Literal(note, lang="tr")))
        else:
            self.graph.add((
                topic_uri, SKOS.editorialNote,
                Literal("[kaynak] kaynak aşama belirlenemedi.", lang="tr"),
            ))

        for var in self.label_variants.get(safe, []) if safe else []:
            self.graph.add((topic_uri, SKOS.altLabel, Literal(var["label"], lang="tr")))
            rule = var.get("rule", "")
            rule_tr = self.variant_rule_descriptions.get(rule, rule)
            rule_part = f" ({rule}: {rule_tr})" if rule else ""
            self.graph.add((
                topic_uri, SKOS.editorialNote,
                Literal(
                    f"[varyant] '{var['label']}' yazımı bu kavram altında "
                    f"birleştirildi{rule_part}.",
                    lang="tr",
                ),
            ))

        self.created_individuals["topics"].add(topic_uri)

    def add_topic_concepts_and_relations(self, topic_data: Dict) -> bool:
        """Konu bireylerini ve aralarındaki SKOS ilişkilerini oluşturur."""
        try:
            logger.info("Creating SKOS concept scheme + topic individuals...")
            self._ensure_concept_scheme()

            self.build_topic_provenance(topic_data)

            for label in topic_data.get("labels", []):
                topic_uri = self.get_topic_uri(label)
                if topic_uri is None:
                    continue
                self._add_topic_individual(label, topic_uri)

            logger.info(
                f"Created {len(self.created_individuals['topics'])} topic individuals"
            )

            logger.info("Adding topic relationships (broader/narrower/related)...")
            stats: Dict[str, int] = {}
            relationship_count = 0
            skipped_unknown = 0
            skipped_endpoints = 0

            for rel in topic_data.get("relationships", []):
                source_uri = self.get_topic_uri(rel.get("source", ""))
                target_uri = self.get_topic_uri(rel.get("target", ""))
                if source_uri is None or target_uri is None:
                    continue

                if (source_uri not in self.created_individuals["topics"]
                        or target_uri not in self.created_individuals["topics"]):
                    skipped_endpoints += 1
                    continue

                rel_type = (rel.get("type") or "").strip().lower()

                if rel_type == "broader":
                    self.graph.add((target_uri, SKOS.broader, source_uri))
                    self.graph.add((source_uri, SKOS.narrower, target_uri))
                elif rel_type == "narrower":
                    self.graph.add((source_uri, SKOS.broader, target_uri))
                    self.graph.add((target_uri, SKOS.narrower, source_uri))
                elif rel_type == "related":
                    self.graph.add((source_uri, SKOS.related, target_uri))
                    self.graph.add((target_uri, SKOS.related, source_uri))
                else:
                    skipped_unknown += 1
                    logger.warning(f"Unknown relationship type, skipping: {rel_type!r}")
                    continue

                stats[rel_type] = stats.get(rel_type, 0) + 1
                relationship_count += 1

            logger.info(
                "Topic relationships: added=%d, skipped_unknown_type=%d, "
                "skipped_unknown_endpoints=%d. Breakdown=%s",
                relationship_count, skipped_unknown, skipped_endpoints, stats,
            )
            return True
        except Exception as e:
            logger.error(f"Failed to add topic concepts/relations: {e}")
            return False

    add_topic_hierarchy = add_topic_concepts_and_relations


    def create_publication_individual(self, publication: Dict) -> Optional[URIRef]:
        """Yayın bireyini veri özellikleriyle birlikte oluşturur."""
        try:
            makale_id = str(publication.get("makale_id", "")).strip()
            if not makale_id:
                return None

            publication_uri = self._publication_uri(makale_id)
            if publication_uri in self.created_individuals["publications"]:
                return publication_uri

            self.graph.add((publication_uri, RDF.type, self.namespace.Yayin))

            raw_type = publication.get("yayin_turu") or publication.get("cit_art_type")
            subtype_local = _normalize_pub_type(raw_type)
            if subtype_local:
                self.graph.add((
                    publication_uri,
                    RDF.type,
                    self.namespace[subtype_local],
                ))
                self.publication_subtype_counts[subtype_local] = (
                    self.publication_subtype_counts.get(subtype_local, 0) + 1
                )

            self.graph.add((publication_uri, self.namespace.kimlik, Literal(makale_id)))

            if publication.get("baslik"):
                self.graph.add((publication_uri, self.namespace.baslik,
                                Literal(publication["baslik"], lang="tr")))
            if publication.get("oz"):
                self.graph.add((publication_uri, self.namespace.oz,
                                Literal(publication["oz"], lang="tr")))
            if publication.get("doi"):
                self.graph.add((publication_uri, self.namespace.doi,
                                Literal(publication["doi"])))
            if publication.get("yil"):
                year_literal = _year_literal(publication["yil"], "yayinYili", makale_id)
                if year_literal is not None:
                    self.graph.add((publication_uri, self.namespace.yayinYili,
                                    year_literal))
            if publication.get("url"):
                self.graph.add((publication_uri, self.namespace.yayinUrl,
                                Literal(publication["url"], datatype=XSD.anyURI)))
            if publication.get("dil"):
                self.graph.add((publication_uri, self.namespace.dil,
                                Literal(publication["dil"])))
            if publication.get("anahtar_kelimeler"):
                keywords = publication["anahtar_kelimeler"]
                if isinstance(keywords, list):
                    keywords_str = "; ".join(str(k) for k in keywords if k)
                else:
                    keywords_str = str(keywords)
                if keywords_str:
                    self.graph.add((publication_uri,
                                    self.namespace.anahtarKelimelerMetni,
                                    Literal(keywords_str, lang="tr")))
            if publication.get("pdf"):
                self.graph.add((publication_uri, self.namespace.pdfUrl,
                                Literal(publication["pdf"], datatype=XSD.anyURI)))
            if publication.get("page_no"):
                self.graph.add((publication_uri, self.namespace.sayfaNumarasi,
                                Literal(publication["page_no"])))
            for date_key, date_prop in (
                ("pub_date", self.namespace.yayinlanmaTarihi),
                ("send_date", self.namespace.gonderimTarihi),
                ("accept_date", self.namespace.kabulTarihi),
            ):
                if publication.get(date_key):
                    date_literal = _datetime_literal(
                        publication[date_key], date_key, makale_id
                    )
                    if date_literal is not None:
                        self.graph.add((publication_uri, date_prop, date_literal))

            self.created_individuals["publications"].add(publication_uri)
            return publication_uri
        except Exception as e:
            logger.error(f"Failed to create publication individual: {e}")
            return None

    def create_article_individual(self, article: Dict) -> Optional[URIRef]:
        """Yayın bireyi oluşturur (create_publication_individual çağrısı)."""
        return self.create_publication_individual(article)


    def create_author_individual(
        self,
        author: Dict,
        publication_uri: URIRef,
        author_index: int,
        publication_id: str,
    ) -> Optional[URIRef]:
        """Yazar ve yazarlık bireylerini oluşturup yayına bağlar."""
        try:
            author_id = author.get("orcid") or author.get("ad_soyad", "")
            if not author_id:
                return None

            author_uri_safe = to_uri_safe(author_id)
            if not author_uri_safe:
                return None

            author_uri = self.namespace[f"Yazar_{author_uri_safe}"]

            if author_uri not in self.created_individuals["authors"]:
                self.graph.add((author_uri, RDF.type, self.namespace.Yazar))
                if author.get("ad_soyad"):
                    self.graph.add((author_uri, self.namespace.yazarAdi,
                                    Literal(author["ad_soyad"])))
                if author.get("orcid"):
                    self.graph.add((author_uri, self.namespace.orcid,
                                    Literal(author["orcid"])))
                self.created_individuals["authors"].add(author_uri)

            if author.get("profil_baglantisi"):
                self.graph.add((author_uri, self.namespace.profilBaglantisi,
                                Literal(author["profil_baglantisi"], datatype=XSD.anyURI)))

            authorship_uri = self.namespace[
                f"Yazarlik_{publication_id}_{author_index}"
            ]
            self.graph.add((authorship_uri, RDF.type, self.namespace.Yazarlik))
            self.graph.add((authorship_uri, self.namespace.yazarSirasi,
                            Literal(author_index, datatype=XSD.integer)))

            self.graph.add((publication_uri, self.namespace.yayininYazarligi, authorship_uri))
            self.graph.add((authorship_uri, self.namespace.yazarliginYayini, publication_uri))
            self.graph.add((authorship_uri, self.namespace.yazarliginYazari, author_uri))
            self.graph.add((author_uri, self.namespace.yazarinYazarligi, authorship_uri))

            self.graph.add((publication_uri, self.namespace.yayininYazari, author_uri))
            self.graph.add((author_uri, self.namespace.yazarinYayini, publication_uri))

            self.created_individuals["authorships"].add(authorship_uri)
            return author_uri
        except Exception as e:
            logger.error(f"Failed to create author individual: {e}")
            return None


    def create_institution_individual(
        self, institution: Any, author_uri: URIRef
    ) -> Optional[URIRef]:
        """Kurum, fakülte, enstitü, MYO ve bölüm bireylerini hiyerarşik olarak oluşturur."""
        try:
            if isinstance(institution, str):
                hierarchy = parse_institution_hierarchy(institution)
                inst_dict: Dict[str, Any] = {
                    "orijinal_ad": institution,
                    "normalize_ad": hierarchy["ana_kurum"] or "Bilinmiyor",
                    "ana_kurum": hierarchy["ana_kurum"],
                    "universite": hierarchy["universite"],
                    "fakulte": hierarchy["fakulte"],
                    "enstitu": hierarchy["enstitu"],
                    "myo": hierarchy["myo"],
                    "bolum": hierarchy["bolum"],
                    "kurum_turu": hierarchy["kurum_turu"],
                    "is_null": hierarchy["is_null"],
                }
            elif isinstance(institution, dict):
                inst_dict = institution
                if (
                    "ana_kurum" not in inst_dict
                    and "universite" not in inst_dict
                ):
                    raw = (
                        inst_dict.get("orijinal_ad")
                        or inst_dict.get("normalize_ad")
                        or ""
                    )
                    hierarchy = parse_institution_hierarchy(raw)
                    inst_dict = {
                        **inst_dict,
                        "ana_kurum": (
                            inst_dict.get("normalize_ad")
                            if inst_dict.get("normalize_ad")
                            and inst_dict.get("normalize_ad") != "Bilinmiyor"
                            else hierarchy["ana_kurum"]
                        ),
                        "universite": hierarchy["universite"],
                        "fakulte": hierarchy["fakulte"],
                        "enstitu": hierarchy["enstitu"],
                        "myo": hierarchy["myo"],
                        "bolum": hierarchy["bolum"],
                        "kurum_turu": (
                            inst_dict.get("kurum_turu")
                            or hierarchy["kurum_turu"]
                        ),
                        "is_null": hierarchy["is_null"],
                    }
                elif "enstitu" not in inst_dict or "myo" not in inst_dict:
                    raw = (
                        inst_dict.get("orijinal_ad")
                        or inst_dict.get("normalize_ad")
                        or ""
                    )
                    hierarchy = parse_institution_hierarchy(raw)
                    inst_dict = {
                        **inst_dict,
                        "enstitu": inst_dict.get("enstitu") or hierarchy["enstitu"],
                        "myo": inst_dict.get("myo") or hierarchy["myo"],
                    }
            else:
                return None

            inst_dict = {
                **inst_dict,
                **{
                    k: _expand_myo_abbreviation(inst_dict[k])
                    for k in _INSTITUTION_NAME_FIELDS if k in inst_dict
                },
            }

            if inst_dict.get("is_null"):
                return None

            ana_kurum = (
                inst_dict.get("ana_kurum")
                or inst_dict.get("normalize_ad")
            )
            if not ana_kurum or ana_kurum == "Bilinmiyor":
                return None

            ana_safe = to_uri_safe(ana_kurum)
            if not ana_safe:
                return None
            ana_uri = self.namespace[f"Kurum_{ana_safe}"]

            kurum_turu = inst_dict.get("kurum_turu")

            if ana_uri not in self.created_individuals["institutions"]:
                self.graph.add((ana_uri, RDF.type, self.namespace.Kurum))
                if kurum_turu in ALLOWED_INSTITUTION_SUBTYPES:
                    self.graph.add((
                        ana_uri, RDF.type, self.namespace[kurum_turu],
                    ))
                self.graph.add((
                    ana_uri, self.namespace.kurumAdi,
                    Literal(ana_kurum, lang="tr"),
                ))
                if kurum_turu:
                    self.graph.add((
                        ana_uri, self.namespace.kurumTuru,
                        Literal(kurum_turu, lang="tr"),
                    ))
                self.created_individuals["institutions"].add(ana_uri)
            elif kurum_turu in ALLOWED_INSTITUTION_SUBTYPES:
                self.graph.add((
                    ana_uri, RDF.type, self.namespace[kurum_turu],
                ))

            ulke = inst_dict.get("ulke")
            if isinstance(ulke, str):
                ulke = ulke.strip()
            if ulke:
                mevcut = list(self.graph.objects(ana_uri, self.namespace.ulke))
                if not mevcut:
                    self.graph.add((
                        ana_uri, self.namespace.ulke,
                        Literal(ulke, lang="tr"),
                    ))
                elif str(mevcut[0]) != str(ulke):
                    logger.warning(
                        f"Kurum '{ana_kurum}' için farklı ülke yok sayıldı: "
                        f"mevcut='{mevcut[0]}', gelen='{ulke}'"
                    )

            fakulte_uri: Optional[URIRef] = None
            fakulte_adi = inst_dict.get("fakulte")
            if fakulte_adi:
                fakulte_combined = f"{ana_kurum}_{fakulte_adi}"
                fakulte_safe = to_uri_safe(fakulte_combined)
                if fakulte_safe:
                    fakulte_uri = self.namespace[f"Fakulte_{fakulte_safe}"]
                    if fakulte_uri not in self.created_individuals["institutions"]:
                        self.graph.add((
                            fakulte_uri, RDF.type, self.namespace.Fakulte,
                        ))
                        self.graph.add((
                            fakulte_uri, FOAF_NAME,
                            Literal(fakulte_adi, lang="tr"),
                        ))
                        self.graph.add((
                            fakulte_uri, RDFS.label,
                            Literal(fakulte_adi, lang="tr"),
                        ))
                        self.graph.add((
                            fakulte_uri,
                            self.namespace.birimiOlduguKurum, ana_uri,
                        ))
                        self.graph.add((
                            ana_uri, self.namespace.altBirimiVar, fakulte_uri,
                        ))
                        self.created_individuals["institutions"].add(fakulte_uri)

            enstitu_uri: Optional[URIRef] = None
            enstitu_adi = inst_dict.get("enstitu")
            if enstitu_adi:
                enstitu_safe = to_uri_safe(f"{ana_kurum}_{enstitu_adi}")
                if enstitu_safe:
                    enstitu_uri = self.namespace[f"Enstitu_{enstitu_safe}"]
                    if enstitu_uri not in self.created_individuals["institutions"]:
                        self.graph.add((
                            enstitu_uri, RDF.type, self.namespace.Enstitu,
                        ))
                        self.graph.add((
                            enstitu_uri, FOAF_NAME,
                            Literal(enstitu_adi, lang="tr"),
                        ))
                        self.graph.add((
                            enstitu_uri, RDFS.label,
                            Literal(enstitu_adi, lang="tr"),
                        ))
                        self.graph.add((
                            enstitu_uri,
                            self.namespace.birimiOlduguKurum, ana_uri,
                        ))
                        self.graph.add((
                            ana_uri, self.namespace.altBirimiVar, enstitu_uri,
                        ))
                        self.created_individuals["institutions"].add(enstitu_uri)

            myo_uri: Optional[URIRef] = None
            myo_adi = inst_dict.get("myo")
            if myo_adi:
                myo_safe = to_uri_safe(f"{ana_kurum}_{myo_adi}")
                if myo_safe:
                    myo_uri = self.namespace[f"MYO_{myo_safe}"]
                    if myo_uri not in self.created_individuals["institutions"]:
                        self.graph.add((
                            myo_uri, RDF.type, self.namespace.MYO,
                        ))
                        self.graph.add((
                            myo_uri, FOAF_NAME, Literal(myo_adi, lang="tr"),
                        ))
                        self.graph.add((
                            myo_uri, RDFS.label, Literal(myo_adi, lang="tr"),
                        ))
                        self.graph.add((
                            myo_uri,
                            self.namespace.birimiOlduguKurum, ana_uri,
                        ))
                        self.graph.add((
                            ana_uri, self.namespace.altBirimiVar, myo_uri,
                        ))
                        self.created_individuals["institutions"].add(myo_uri)

            bolum_uri: Optional[URIRef] = None
            bolum_adi = inst_dict.get("bolum")
            if bolum_adi:
                bolum_parts: List[str] = [ana_kurum]
                if fakulte_adi:
                    bolum_parts.append(fakulte_adi)
                if enstitu_adi:
                    bolum_parts.append(enstitu_adi)
                if myo_adi:
                    bolum_parts.append(myo_adi)
                bolum_parts.append(bolum_adi)
                bolum_combined = "_".join(bolum_parts)
                bolum_safe = to_uri_safe(bolum_combined)
                if bolum_safe:
                    bolum_uri = self.namespace[f"Bolum_{bolum_safe}"]
                    if bolum_uri not in self.created_individuals["institutions"]:
                        parent_uri = (
                            enstitu_uri or myo_uri or fakulte_uri or ana_uri
                        )
                        self.graph.add((
                            bolum_uri, RDF.type, self.namespace.Bolum,
                        ))
                        self.graph.add((
                            bolum_uri, FOAF_NAME,
                            Literal(bolum_adi, lang="tr"),
                        ))
                        self.graph.add((
                            bolum_uri, RDFS.label,
                            Literal(bolum_adi, lang="tr"),
                        ))
                        self.graph.add((
                            bolum_uri,
                            self.namespace.birimiOlduguKurum, parent_uri,
                        ))
                        self.graph.add((
                            parent_uri, self.namespace.altBirimiVar, bolum_uri,
                        ))
                        self.created_individuals["institutions"].add(bolum_uri)

            self.graph.add((
                author_uri, self.namespace.kurumaBaglidir, ana_uri,
            ))
            self.graph.add((
                ana_uri, self.namespace.kurumunYazari, author_uri,
            ))

            unit_uri = bolum_uri or enstitu_uri or myo_uri or fakulte_uri
            if unit_uri is not None:
                self.graph.add((
                    author_uri, self.namespace.birimeBaglidir, unit_uri,
                ))
                self.graph.add((
                    unit_uri, self.namespace.biriminYazari, author_uri,
                ))

            target_uri = unit_uri or ana_uri
            return target_uri

        except Exception as e:
            logger.error(f"Failed to create institution individual: {e}")
            return None


    def create_journal_individual(
        self, journal: Dict, publication_uri: URIRef, publication_year: Any = None
    ) -> Tuple[Optional[URIRef], Optional[URIRef]]:
        """Dergi ve dergi sayısı bireylerini oluşturup yayına bağlar."""
        try:
            journal_name = ""
            if isinstance(journal, dict):
                journal_name = journal.get("ad") or journal.get("dergi_adi") or ""
            elif isinstance(journal, str):
                journal_name = journal
            if not journal_name:
                return None, None

            journal_uri_safe = to_uri_safe(journal_name)
            if not journal_uri_safe:
                return None, None

            journal_uri = self.namespace[f"Dergi_{journal_uri_safe}"]

            if journal_uri not in self.created_individuals["journals"]:
                self.graph.add((journal_uri, RDF.type, self.namespace.Dergi))
                self.graph.add((journal_uri, self.namespace.dergiAdi,
                                Literal(journal_name, lang="tr")))
                if isinstance(journal, dict) and journal.get("issn"):
                    self.graph.add((journal_uri, self.namespace.issn,
                                    Literal(journal["issn"])))
                self.created_individuals["journals"].add(journal_uri)

            self.graph.add((publication_uri, self.namespace.yayininDergisi, journal_uri))
            self.graph.add((journal_uri, self.namespace.dergininYayini, publication_uri))

            cilt = ""
            sayi = ""
            if isinstance(journal, dict):
                cilt = str(journal.get("cilt") or "").strip()
                sayi = str(journal.get("sayi") or "").strip()
            yil = str(publication_year or "").strip()

            issue_uri: Optional[URIRef] = None
            if cilt or sayi or yil:
                issue_uri = self._journal_issue_uri(journal_uri_safe, cilt, sayi, yil)
                if issue_uri not in self.created_individuals["journal_issues"]:
                    self.graph.add((issue_uri, RDF.type, self.namespace.DergiSayisi))
                    if cilt:
                        self.graph.add((issue_uri, self.namespace.cilt,
                                        Literal(cilt)))
                    if sayi:
                        self.graph.add((issue_uri, self.namespace.sayi,
                                        Literal(sayi)))
                    if yil:
                        year_literal = _year_literal(yil, "sayiYili", issue_uri)
                        if year_literal is not None:
                            self.graph.add((issue_uri, self.namespace.sayiYili,
                                            year_literal))
                    self.graph.add((issue_uri, self.namespace.aitOlduguDergi, journal_uri))
                    self.graph.add((journal_uri, self.namespace.dergiSayisi, issue_uri))
                    self.created_individuals["journal_issues"].add(issue_uri)
                self.graph.add((publication_uri,
                                self.namespace.dergiSayisindaYayinlandi, issue_uri))
                self.graph.add((issue_uri, self.namespace.sayidakiYayin, publication_uri))

            return journal_uri, issue_uri
        except Exception as e:
            logger.error(f"Failed to create journal/issue individual: {e}")
            return None, None


    def _remap_label(self, label: Any) -> Any:
        """Eşanlamlı varyantı tercih edilen etikete yönlendirir."""
        if isinstance(label, str) and self.label_remap:
            return self.label_remap.get(label, self.label_remap.get(label.strip().lower(), label))
        return label

    def link_publication_to_topics(
        self, publication_uri: URIRef, topics: List[str]
    ) -> int:
        """Yayını konularına bağlar."""
        linked_count = 0
        linked: Set[URIRef] = set()
        for topic_label in topics or []:
            topic_label = self._remap_label(topic_label)
            topic_uri = self.get_topic_uri(topic_label)
            if topic_uri is None:
                continue
            if topic_uri not in self.created_individuals["topics"]:
                self._add_topic_individual(topic_label, topic_uri)

            if self.label_remap and topic_uri in linked:
                continue
            linked.add(topic_uri)
            self.graph.add((publication_uri, self.namespace.yayininKonusu, topic_uri))
            self.graph.add((topic_uri, self.namespace.konudakiYayin, publication_uri))
            linked_count += 1
        return linked_count

    def link_article_to_topics(self, article_uri: URIRef, topics: List[str]) -> int:
        """Yayını konularına bağlar (link_publication_to_topics çağrısı)."""
        return self.link_publication_to_topics(article_uri, topics)


    def populate_from_data(self, publications: List[Dict]) -> Dict[str, int]:
        """Tüm yayın kayıtlarından ontoloji bireylerini oluşturur."""
        stats: Dict[str, int] = {
            "publications": 0,
            "publications_with_subtype": 0,
            "authors": 0,
            "authorships": 0,
            "institutions": 0,
            "journals": 0,
            "journal_issues": 0,
            "topic_links": 0,
            "errors": 0,
        }

        logger.info(f"Populating ontology with {len(publications)} publications...")

        with tqdm(total=len(publications), desc="Processing publications") as pbar:
            for publication in publications:
                try:
                    if not validate_required_fields(publication, ["makale_id", "baslik"]):
                        stats["errors"] += 1
                        pbar.update(1)
                        continue

                    publication_uri = self.create_publication_individual(publication)
                    if not publication_uri:
                        stats["errors"] += 1
                        pbar.update(1)
                        continue

                    stats["publications"] += 1
                    raw_type = (publication.get("yayin_turu")
                                or publication.get("cit_art_type"))
                    if _normalize_pub_type(raw_type):
                        stats["publications_with_subtype"] += 1

                    publication_id = str(publication.get("makale_id", ""))

                    for idx, author in enumerate(publication.get("yazarlar", [])):
                        author_uri = self.create_author_individual(
                            author, publication_uri, idx + 1, publication_id
                        )
                        if author_uri:
                            stats["authors"] += 1
                            stats["authorships"] += 1
                            if author.get("kurum"):
                                inst_uri = self.create_institution_individual(
                                    author["kurum"], author_uri
                                )
                                if inst_uri:
                                    stats["institutions"] += 1

                    if publication.get("dergi"):
                        journal_uri, issue_uri = self.create_journal_individual(
                            publication["dergi"], publication_uri,
                            publication.get("yil"),
                        )
                        if journal_uri:
                            stats["journals"] += 1
                        if issue_uri:
                            stats["journal_issues"] += 1

                    topic_count = self.link_publication_to_topics(
                        publication_uri, publication.get("konular", [])
                    )
                    stats["topic_links"] += topic_count

                except Exception as e:
                    logger.error(
                        f"Error processing publication "
                        f"{publication.get('makale_id', 'unknown')}: {e}"
                    )
                    stats["errors"] += 1

                pbar.update(1)

        stats["publications"] = len(self.created_individuals["publications"])
        stats["authors"] = len(self.created_individuals["authors"])
        stats["authorships"] = len(self.created_individuals["authorships"])
        stats["institutions"] = len(self.created_individuals["institutions"])
        stats["journals"] = len(self.created_individuals["journals"])
        stats["journal_issues"] = len(self.created_individuals["journal_issues"])
        stats["subtype_breakdown"] = dict(self.publication_subtype_counts)
        return stats

    def add_inferred_triples(self) -> int:
        """Konular için geçişli broader/narrower çıkarımlarını ekler."""
        logger.info("Computing SKOS broader/narrower transitive closure...")
        added = 0
        try:
            broader_pairs = set(self.graph.subject_objects(SKOS.broader))

            adj: Dict[URIRef, Set[URIRef]] = {}
            for s, o in broader_pairs:
                if isinstance(s, URIRef) and isinstance(o, URIRef):
                    adj.setdefault(s, set()).add(o)

            for start in list(adj.keys()):
                visited: Set[URIRef] = set()
                stack: List[URIRef] = list(adj.get(start, set()))
                while stack:
                    node = stack.pop()
                    if node in visited:
                        continue
                    visited.add(node)
                    stack.extend(adj.get(node, set()))

                for ancestor in visited:
                    if (start, SKOS.broaderTransitive, ancestor) not in self.graph:
                        self.graph.add((start, SKOS.broaderTransitive, ancestor))
                        added += 1
                    if (ancestor, SKOS.narrowerTransitive, start) not in self.graph:
                        self.graph.add((ancestor, SKOS.narrowerTransitive, start))
                        added += 1

            logger.info(f"Added {added} transitive SKOS triples")
            return added
        except Exception as e:
            logger.error(f"Failed to compute transitive closure: {e}")
            return 0


    def validate_populated_ontology(self) -> Dict[str, Any]:
        """Doldurulmuş ontolojiyi yayın merkezli kurallara göre doğrular."""
        validation_results: Dict[str, Any] = {
            "total_triples": len(self.graph),
            "individuals_count": {
                k: len(v) for k, v in self.created_individuals.items()
            },
            "publications_without_title": [],
            "publications_without_authors": [],
            "publications_without_journal": [],
            "publications_without_journal_issue": [],
            "publications_without_topics": [],
            "publications_without_subtype": [],
            "authors_without_institution": [],
            "authors_with_unit_without_institution": [],
            "unit_links_to_main_institution": [],
            "unit_link_coverage": {"with_unit": 0, "without_unit": 0},
            "institutions_without_subtype": [],
            "fakulte_without_parent": [],
            "enstitu_without_parent": [],
            "bolum_without_parent": [],
            "authorships_missing_order": [],
            "authorships_missing_links": [],
            "topic_links_to_non_konu": [],
            "topic_links_to_non_skos_concept": [],
            "legacy_makale_artifacts": [],
            "warnings": [],
            "errors": [],
        }

        for pub_uri in self.created_individuals["publications"]:
            if not any(self.graph.objects(pub_uri, self.namespace.baslik)):
                validation_results["publications_without_title"].append(str(pub_uri))
            if not any(self.graph.objects(pub_uri, self.namespace.yayininYazari)):
                validation_results["publications_without_authors"].append(str(pub_uri))
            if not any(self.graph.objects(pub_uri, self.namespace.yayininDergisi)):
                validation_results["publications_without_journal"].append(str(pub_uri))
            if not any(self.graph.objects(
                pub_uri, self.namespace.dergiSayisindaYayinlandi
            )):
                validation_results["publications_without_journal_issue"].append(
                    str(pub_uri)
                )
            if not any(self.graph.objects(pub_uri, self.namespace.yayininKonusu)):
                validation_results["publications_without_topics"].append(str(pub_uri))
            types = list(self.graph.objects(pub_uri, RDF.type))
            has_subtype = any(
                isinstance(t, URIRef)
                and str(t).startswith(str(self.namespace))
                and t != self.namespace.Yayin
                for t in types
            )
            if not has_subtype:
                validation_results["publications_without_subtype"].append(str(pub_uri))

        for author_uri in self.created_individuals["authors"]:
            has_institution = any(
                self.graph.objects(author_uri, self.namespace.kurumaBaglidir)
            )
            has_unit = any(
                self.graph.objects(author_uri, self.namespace.birimeBaglidir)
            )
            if not has_institution:
                validation_results["authors_without_institution"].append(str(author_uri))
            if has_unit and not has_institution:
                validation_results["authors_with_unit_without_institution"].append(
                    str(author_uri)
                )
            if has_unit:
                validation_results["unit_link_coverage"]["with_unit"] += 1
            else:
                validation_results["unit_link_coverage"]["without_unit"] += 1

        for _s, _p, o in self.graph.triples(
            (None, self.namespace.birimeBaglidir, None)
        ):
            if (o, RDF.type, self.namespace.Kurum) in self.graph:
                validation_results["unit_links_to_main_institution"].append(str(o))

        for inst_uri in self.created_individuals["institutions"]:
            types = list(self.graph.objects(inst_uri, RDF.type))
            if (inst_uri, RDF.type, self.namespace.Kurum) not in self.graph:
                continue
            has_subtype = any(
                isinstance(t, URIRef)
                and str(t).startswith(str(self.namespace))
                and t != self.namespace.Kurum
                for t in types
            )
            if not has_subtype:
                validation_results["institutions_without_subtype"].append(str(inst_uri))

        for s, _p, _o in self.graph.triples(
            (None, RDF.type, self.namespace.Fakulte)
        ):
            if not any(self.graph.objects(s, self.namespace.birimiOlduguKurum)):
                validation_results["fakulte_without_parent"].append(str(s))

        for s, _p, _o in self.graph.triples(
            (None, RDF.type, self.namespace.Enstitu)
        ):
            if not any(self.graph.objects(s, self.namespace.birimiOlduguKurum)):
                validation_results["enstitu_without_parent"].append(str(s))

        for s, _p, _o in self.graph.triples(
            (None, RDF.type, self.namespace.Bolum)
        ):
            if not any(self.graph.objects(s, self.namespace.birimiOlduguKurum)):
                validation_results["bolum_without_parent"].append(str(s))

        for ar_uri in self.created_individuals["authorships"]:
            if not any(self.graph.objects(ar_uri, self.namespace.yazarSirasi)):
                validation_results["authorships_missing_order"].append(str(ar_uri))
            has_pub = any(self.graph.objects(ar_uri, self.namespace.yazarliginYayini))
            has_author = any(self.graph.objects(ar_uri, self.namespace.yazarliginYazari))
            if not (has_pub and has_author):
                validation_results["authorships_missing_links"].append(str(ar_uri))

        for _s, _p, o in self.graph.triples((None, self.namespace.yayininKonusu, None)):
            if (o, RDF.type, self.namespace.Konu) not in self.graph:
                validation_results["topic_links_to_non_konu"].append(str(o))
            if (o, RDF.type, SKOS.Concept) not in self.graph:
                validation_results["topic_links_to_non_skos_concept"].append(str(o))

        legacy_predicates = [
            self.namespace.yayinlandi, self.namespace.yayini,
            self.namespace.calisir, self.namespace.calisani,
            self.namespace.konusu, self.namespace.konuIcerir,
            self.namespace.makaleninYazarligi, self.namespace.yazarlikMakalesi,
            self.namespace.yazari, self.namespace.yazdi,
            self.namespace.adSoyad, self.namespace.anahtarKelimeler,
        ]
        for pred in legacy_predicates:
            for s, _p, _o in self.graph.triples((None, pred, None)):
                validation_results["legacy_makale_artifacts"].append(
                    f"{pred} on {s}"
                )

        for s, _p, _o in self.graph.triples((None, RDF.type, self.namespace.Makale)):
            validation_results["legacy_makale_artifacts"].append(
                f"Makale type on {s}"
            )

        if validation_results["publications_without_topics"]:
            validation_results["warnings"].append(
                f"{len(validation_results['publications_without_topics'])} "
                "yayın konu bağlantısı içermiyor"
            )
        if validation_results["publications_without_subtype"]:
            validation_results["warnings"].append(
                f"{len(validation_results['publications_without_subtype'])} "
                "yayın için alt tür (ArastirmaMakalesi vb.) atanamadı"
            )
        if validation_results["institutions_without_subtype"]:
            validation_results["warnings"].append(
                f"{len(validation_results['institutions_without_subtype'])} "
                "kurum için alt tür (Universite, Fakulte, Bolum vb.) atanamadı"
            )
        if validation_results["fakulte_without_parent"]:
            validation_results["warnings"].append(
                f"{len(validation_results['fakulte_without_parent'])} "
                "fakülte için üst kurum bağlantısı yok"
            )
        if validation_results["enstitu_without_parent"]:
            validation_results["warnings"].append(
                f"{len(validation_results['enstitu_without_parent'])} "
                "enstitü için üst kurum bağlantısı yok"
            )
        if validation_results["bolum_without_parent"]:
            validation_results["warnings"].append(
                f"{len(validation_results['bolum_without_parent'])} "
                "bölüm için üst kurum bağlantısı yok"
            )
        if validation_results["publications_without_authors"]:
            validation_results["warnings"].append(
                f"{len(validation_results['publications_without_authors'])} "
                "yayının yazarı yok"
            )
        if validation_results["publications_without_journal"]:
            validation_results["errors"].append(
                f"{len(validation_results['publications_without_journal'])} "
                "yayının dergisi yok"
            )
        if validation_results["topic_links_to_non_konu"]:
            validation_results["errors"].append(
                "Bazı yayininKonusu hedefleri ao:Konu tipinde değil"
            )
        if validation_results["topic_links_to_non_skos_concept"]:
            validation_results["errors"].append(
                "Bazı yayininKonusu hedefleri skos:Concept tipinde değil"
            )
        if validation_results["authorships_missing_order"]:
            validation_results["errors"].append(
                "Bazı Yazarlik bireylerinde yazarSirasi eksik"
            )
        if validation_results["authorships_missing_links"]:
            validation_results["errors"].append(
                "Bazı Yazarlik bireylerinde yayın veya yazar bağlantısı eksik"
            )
        if validation_results["legacy_makale_artifacts"]:
            validation_results["errors"].append(
                "Eski Makale merkezli model artefaktları tespit edildi"
            )
        if validation_results["authors_with_unit_without_institution"]:
            validation_results["errors"].append(
                f"{len(validation_results['authors_with_unit_without_institution'])} "
                "yazarda birim bağı var ama ana kurum bağı yok"
            )
        if validation_results["unit_links_to_main_institution"]:
            validation_results["errors"].append(
                "Bazı birimeBaglidir hedefleri ana kurum (ao:Kurum) bireyi"
            )

        self._validate_skos(validation_results)

        validation_results["is_valid"] = not validation_results["errors"]
        return validation_results

    def _validate_skos(self, validation_results: Dict[str, Any]) -> None:
        """SKOS bütünlük ve kalite denetimlerini yapar."""
        g = self.graph
        concepts: Set[URIRef] = {
            c for c in g.subjects(RDF.type, SKOS.Concept) if isinstance(c, URIRef)
        }

        def _pairs(pred: URIRef) -> Set[Tuple[URIRef, URIRef]]:
            """Verilen SKOS özelliği için kavram çiftlerini döndürür."""
            return {
                (s, o) for s, o in g.subject_objects(pred)
                if s in concepts and isinstance(o, URIRef)
            }

        broader = _pairs(SKOS.broader)
        narrower = _pairs(SKOS.narrower)
        related = _pairs(SKOS.related)
        broader_transitive = _pairs(SKOS.broaderTransitive)

        parents: Dict[URIRef, Set[URIRef]] = {}
        for s, o in broader:
            parents.setdefault(s, set()).add(o)

        def _ancestors(start: URIRef) -> Set[URIRef]:
            """Bir kavramın tüm üst kavramlarını döndürür."""
            seen: Set[URIRef] = set()
            stack = list(parents.get(start, ()))
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                stack.extend(parents.get(node, ()))
            return seen

        closure: Dict[URIRef, Set[URIRef]] = {c: _ancestors(c) for c in concepts}
        closure_pairs: Set[Tuple[URIRef, URIRef]] = {
            (c, a) for c, ancs in closure.items() for a in ancs
        }

        def _uris(items: Set[URIRef]) -> List[str]:
            """URI kümesini sıralı metin listesine çevirir."""
            return sorted(str(x) for x in items)

        def _pair_list(items: Set[Tuple[URIRef, URIRef]]) -> List[List[str]]:
            """URI çiftlerini sıralı listeye çevirir."""
            return sorted([str(a), str(b)] for a, b in items)

        def _unordered(pairs: Set[Tuple[URIRef, URIRef]]) -> Set[Tuple[URIRef, URIRef]]:
            """Çiftleri yönden bağımsız biçimde normalize eder."""
            return {(a, b) if str(a) <= str(b) else (b, a) for a, b in pairs}

        cycles = {c for c, ancs in closure.items() if c in ancs}

        s27 = _unordered({
            (a, b) for a, b in related
            if a != b and (b in closure.get(a, ()) or a in closure.get(b, ()))
        })

        s14: Set[URIRef] = set()
        s13: Set[URIRef] = set()
        no_pref: Set[URIRef] = set()
        for c in concepts:
            prefs = list(g.objects(c, SKOS.prefLabel))
            if not prefs:
                no_pref.add(c)
                continue
            langs = [p.language if isinstance(p, Literal) else None for p in prefs]
            if len(langs) != len(set(langs)):
                s14.add(c)
            if set(prefs) & set(g.objects(c, SKOS.altLabel)):
                s13.add(c)

        self_linked = {s for s, o in broader | related if s == o}

        related_asym = {(a, b) for a, b in related if (b, a) not in related}

        broader_without_narrower = {
            (a, b) for a, b in broader if (b, SKOS.narrower, a) not in g
        }
        narrower_without_broader = {
            (a, b) for a, b in narrower if (b, SKOS.broader, a) not in g
        }

        bt_extra = broader_transitive - closure_pairs
        bt_missing = closure_pairs - broader_transitive

        redundant = {
            (c, p2)
            for c, ps in parents.items()
            for p2 in ps
            if any(p1 != p2 and p2 in _ancestors(p1) for p1 in ps)
        }

        linked: Set[URIRef] = set()
        for pred in (SKOS.broader, SKOS.narrower, SKOS.related):
            for s, o in g.subject_objects(pred):
                linked.add(s)
                linked.add(o)
        isolated = concepts - linked

        has_parent = {a for a, _ in broader} | {b for _, b in narrower}
        has_child = {b for _, b in broader} | {a for a, _ in narrower}
        roots = {c for c in concepts if c not in has_parent and c in has_child}

        sibling_related = _unordered({
            (a, b) for a, b in related
            if a != b and parents.get(a, set()) & parents.get(b, set())
        })

        top_concept_triples = (
            len(list(g.triples((None, SKOS.topConceptOf, None))))
            + len(list(g.triples((None, SKOS.hasTopConcept, None))))
        )

        mapping_counts = {
            name: len(list(g.triples((None, pred, None))))
            for name, pred in (
                ("exactMatch", SKOS.exactMatch),
                ("closeMatch", SKOS.closeMatch),
                ("broadMatch", SKOS.broadMatch),
                ("narrowMatch", SKOS.narrowMatch),
                ("relatedMatch", SKOS.relatedMatch),
            )
        }

        skos_results: Dict[str, Any] = {
            "concept_count": len(concepts),
            "broader_transitive_closure_pairs": len(closure_pairs),
            "broader_transitive_triples": len(broader_transitive),
            "hierarchy_cycles": _uris(cycles),
            "s27_related_and_broader_transitive": _pair_list(s27),
            "s14_multiple_preflabels_same_lang": _uris(s14),
            "s13_preflabel_equals_altlabel": _uris(s13),
            "concepts_without_preflabel": _uris(no_pref),
            "self_linked_concepts": _uris(self_linked),
            "asymmetric_related": _pair_list(related_asym),
            "broader_without_narrower": _pair_list(broader_without_narrower),
            "narrower_without_broader": _pair_list(narrower_without_broader),
            "broader_transitive_extra": _pair_list(bt_extra),
            "broader_transitive_missing": _pair_list(bt_missing),
            "hierarchical_redundancy": _pair_list(redundant),
            "concepts_without_relations": _uris(isolated),
            "root_concept_count": len(roots),
            "sibling_related_pair_count": len(sibling_related),
            "top_concept_triple_count": top_concept_triples,
            "mapping_triple_counts": mapping_counts,
        }
        validation_results["skos"] = skos_results

        errors = validation_results["errors"]
        warnings = validation_results["warnings"]
        if cycles:
            errors.append(f"SKOS: {len(cycles)} kavram broader hiyerarşisinde döngü içinde (kendi atası)")
        if s27:
            errors.append(f"SKOS S27: {len(s27)} kavram çifti hem related hem broaderTransitive ile bağlı")
        if s14:
            errors.append(f"SKOS S14: {len(s14)} kavramda aynı dilde birden fazla prefLabel var")
        if s13:
            errors.append(f"SKOS S13: {len(s13)} kavramda aynı değer hem prefLabel hem altLabel")
        if no_pref:
            errors.append(f"SKOS: {len(no_pref)} kavramın prefLabel'i yok")
        if self_linked:
            errors.append(f"SKOS: {len(self_linked)} kavram kendine broader/related ile bağlı")
        if related_asym:
            errors.append(f"SKOS: {len(related_asym)} related ilişkisinin karşı yönü yazılmamış")
        if broader_without_narrower:
            errors.append(f"SKOS: {len(broader_without_narrower)} broader ilişkisinin narrower karşılığı yok")
        if narrower_without_broader:
            errors.append(f"SKOS: {len(narrower_without_broader)} narrower ilişkisinin broader karşılığı yok")
        if bt_extra:
            errors.append(f"SKOS: {len(bt_extra)} broaderTransitive üçlüsü broader kapanışında yok (fazla)")
        if bt_missing:
            errors.append(f"SKOS: broader kapanışındaki {len(bt_missing)} çift broaderTransitive olarak yazılmamış (eksik)")
        if redundant:
            warnings.append(f"SKOS: {len(redundant)} gereksiz hiyerarşik broader ilişkisi (başka üst kavram üzerinden zaten ulaşılabiliyor)")
        if isolated:
            warnings.append(f"SKOS: {len(isolated)} kavramın hiç broader/narrower/related ilişkisi yok")


    def save_ontology(self, filename: Optional[str] = None) -> bool:
        """Ontolojiyi dosyaya kaydeder."""
        if filename is None:
            filename = FILE_PATHS['output_ontology']
        try:
            self.graph.serialize(
                destination=filename,
                format=ONTOLOGY_CONFIG['format'],
            )
            logger.info(f"Ontology saved to {filename}")

            stats = {
                "total_triples": len(self.graph),
                "individuals": {
                    k: len(v) for k, v in self.created_individuals.items()
                },
                "subtype_breakdown": dict(self.publication_subtype_counts),
                "namespaces": [(p, str(n)) for p, n in self.graph.namespaces()],
            }
            stats_filename = filename.replace('.owl', '_istatistikler.json')
            save_json_file(stats, stats_filename)
            return True
        except Exception as e:
            logger.error(f"Failed to save ontology: {e}")
            return False


def main() -> None:
    """Ontoloji doldurma adımını çalıştırır."""
    logger.info("Starting ontology population (publication-centric model)...")

    populator = OntologyPopulator()

    if not populator.load_schema():
        logger.error("Failed to load schema. Exiting.")
        return

    main_data, topic_data = populator.load_data()
    if not main_data or not topic_data:
        logger.error("Failed to load required data. Exiting.")
        return

    if not populator.add_topic_concepts_and_relations(topic_data):
        logger.error("Failed to add topic concepts/relations. Continuing anyway...")

    population_stats = populator.populate_from_data(main_data)
    populator.add_inferred_triples()

    validation_results = populator.validate_populated_ontology()

    validation_path = FILE_PATHS['output_ontology'].replace('.owl', '_dogrulama.json')
    save_json_file(validation_results, validation_path)

    if populator.save_ontology():
        logger.info("Ontology population completed successfully")

        save_run_manifest(
            step_name="owl_sema_doldur",
            input_files=[
                FILE_PATHS['schema_file'],
                FILE_PATHS['final_dataset'],
                FILE_PATHS['ontology_data'],
                FILE_PATHS['article_topics'],
            ],
            output_files=[
                FILE_PATHS['output_ontology'],
                validation_path,
            ],
            counts={
                "total_triples": validation_results["total_triples"],
                **{f"individuals.{k}": v
                   for k, v in validation_results["individuals_count"].items()},
                **{f"population.{k}": v for k, v in population_stats.items()
                   if isinstance(v, int)},
            },
            script="owl_sema_doldur.py",
            notes=(
                "Yayın merkezli ABox; kurum bireyleri tür bazlı sınıf atamalarıyla "
                "(Universite vb.) zenginleştirildi. SKOS broader/narrower transitif kapanışı "
                "otomatik hesaplandı. Konu bireylerine köken kaydı (kaynak aşama, kanıt "
                "cümlesi, ilişki gerekçesi) skos:editorialNote olarak eklendi."
            ),
        )

        print("\n=== Ontology Population Summary (Yayın merkezli) ===")
        print(f"Total triples: {validation_results['total_triples']}")
        print("\nIndividuals created:")
        for ind_type, count in validation_results["individuals_count"].items():
            print(f"  - {ind_type}: {count}")

        print("\nPopulation statistics:")
        for stat_name, count in population_stats.items():
            print(f"  - {stat_name}: {count}")

        skos_results = validation_results.get("skos", {})
        if skos_results:
            print("\nSKOS checks:")
            for key, value in skos_results.items():
                shown = len(value) if isinstance(value, list) else value
                print(f"  - {key}: {shown}")

        if validation_results["warnings"]:
            print(f"\nWarnings: {validation_results['warnings']}")
        if validation_results["errors"]:
            print(f"\nErrors: {validation_results['errors']}")

        print(f"\nOutput file: {FILE_PATHS['output_ontology']}")
        print(f"Validation report: {validation_path}")
    else:
        logger.error("Failed to save populated ontology")


if __name__ == "__main__":
    main()
