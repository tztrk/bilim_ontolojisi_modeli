# owl_sema_olustur.py - Yayın merkezli ontoloji şemasını (TBox) oluşturur (8. adım).

import rdflib
from rdflib import Graph, URIRef, Literal, Namespace
from rdflib.namespace import RDF, RDFS, OWL, XSD, SKOS
from typing import Dict, List, Tuple, Optional, Union, Iterable
from datetime import datetime

from config import FILE_PATHS, ONTOLOGY_CONFIG
from utils import logger, save_json_file, save_run_manifest


DCTERMS = Namespace("http://purl.org/dc/terms/")
BIBO = Namespace("http://purl.org/ontology/bibo/")
FABIO = Namespace("http://purl.org/spar/fabio/")
FOAF = Namespace("http://xmlns.com/foaf/0.1/")
VIVO = Namespace("http://vivoweb.org/ontology/core#")
ORG = Namespace("http://www.w3.org/ns/org#")
SCHEMA = Namespace("https://schema.org/")


CLASS_CATALOG: Dict[str, Dict] = {
    "Yayin": {
        "label": "Yayın",
        "comment": (
            "Bilimsel bir yayını temsil eden çekirdek sınıf; "
            "araştırma makalesi, derleme, editoryal vb. yayın türlerinin üst sınıfıdır."
        ),
    },
    "ArastirmaMakalesi": {
        "label": "Araştırma Makalesi",
        "comment": "Özgün araştırma sonuçlarını sunan akademik yayın.",
    },
    "DerlemeMakale": {
        "label": "Derleme Makale",
        "comment": "Mevcut literatürü sistematik biçimde özetleyen yayın.",
    },
    "EditoreMektup": {
        "label": "Editöre Mektup",
        "comment": "Editöre yazılmış kısa görüş veya değerlendirme yazısı.",
    },
    "KitapIncelemesi": {
        "label": "Kitap İncelemesi",
        "comment": "Bir kitabın akademik değerlendirmesini sunan yayın.",
    },
    "Editoryal": {
        "label": "Editoryal",
        "comment": "Dergi editörü tarafından yazılan giriş veya yorum yazısı.",
    },
    "Yazar": {
        "label": "Yazar",
        "comment": "Bir yayının yazarı olan kişi.",
    },
    "Yazarlik": {
        "label": "Yazarlık",
        "comment": (
            "Bir yayın ile bir yazar arasındaki sıralı yazarlık ilişkisini "
            "modelleyen ara (n-ary) varlık."
        ),
    },
    "Kurum": {
        "label": "Kurum",
        "comment": "Yazarın bağlı olduğu organizasyon (üniversite, araştırma merkezi vb.).",
    },
    "Universite": {
        "label": "Üniversite",
        "comment": "Yükseköğretim kurumu türündeki Kurum.",
        "equivalent_class": VIVO.University,
    },
    "Fakulte": {
        "label": "Fakülte",
        "comment": "Üniversiteye bağlı akademik fakülte birimi.",
    },
    "Enstitu": {
        "label": "Enstitü",
        "comment": "Üniversiteye bağlı lisansüstü enstitü birimi.",
    },
    "Bolum": {
        "label": "Bölüm",
        "comment": "Fakülte içindeki akademik bölüm birimi.",
    },
    "MYO": {
        "label": "MYO",
        "comment": "Bir üniversiteye bağlı meslek yüksekokulu birimi.",
    },
    "ArastirmaMerkezi": {
        "label": "Araştırma Merkezi",
        "comment": "Akademik veya kamu kapsamlı araştırma merkezi (TÜBİTAK, ULAKBİM vb.).",
    },
    "Hastane": {
        "label": "Hastane",
        "comment": "Sağlık hizmeti sunan ve klinik araştırma yürütebilen hastane kurumu.",
    },
    "Dernek": {
        "label": "Dernek",
        "comment": "Meslek derneği veya sivil toplum kuruluşu (örn. Türk Kütüphaneciler Derneği).",
    },
    "KamuKurumu": {
        "label": "Kamu Kurumu",
        "comment": "Bakanlık, müdürlük, milli kütüphane gibi kamu yönetimi kurumu.",
    },
    "MeslekYuksekokulu": {
        "label": "Meslek Yüksekokulu",
        "comment": "Bir üniversiteye bağlı olmayan, bağımsız meslek yüksekokulu.",
    },
    "Dergi": {
        "label": "Dergi",
        "comment": "Yayınların yer aldığı süreli akademik dergi.",
        "equivalent_class": BIBO.Journal,
    },
    "DergiSayisi": {
        "label": "Dergi Sayısı",
        "comment": "Belirli bir cilt, sayı ve yıl ile tanımlı dergi sayısı.",
        "equivalent_class": BIBO.Issue,
    },
    "Konu": {
        "label": "Konu",
        "comment": (
            "Yayınların içeriksel temsilinde kullanılan kavramsal etiket. "
            "Tekil konu başlıkları ABox'ta ao:Konu bireyi + skos:Concept olarak modellenir."
        ),
    },
}

LOCAL_SUBCLASS_AXIOMS: List[Tuple[str, str]] = [
    ("ArastirmaMakalesi", "Yayin"),
    ("DerlemeMakale", "Yayin"),
    ("EditoreMektup", "Yayin"),
    ("KitapIncelemesi", "Yayin"),
    ("Editoryal", "Yayin"),
    ("Universite", "Kurum"),
    ("ArastirmaMerkezi", "Kurum"),
    ("Hastane", "Kurum"),
    ("Dernek", "Kurum"),
    ("KamuKurumu", "Kurum"),
    ("MeslekYuksekokulu", "Kurum"),
]

EXTERNAL_SUBCLASS_AXIOMS: List[Tuple[str, URIRef]] = [
    ("Yayin", BIBO.Document),
    ("ArastirmaMakalesi", FABIO.ResearchPaper),
    ("DerlemeMakale", FABIO.ReviewArticle),
    ("EditoreMektup", FABIO.Letter),
    ("KitapIncelemesi", FABIO.BookReview),
    ("Editoryal", FABIO.JournalEditorial),
    ("Yazar", FOAF.Person),
    ("Yazarlik", VIVO.Authorship),
    ("Kurum", ORG.Organization),
    ("Fakulte", ORG.OrganizationalUnit),
    ("Enstitu", ORG.OrganizationalUnit),
    ("Bolum", ORG.OrganizationalUnit),
    ("MYO", ORG.OrganizationalUnit),
    ("Konu", SKOS.Concept),
]


DATATYPE_PROPERTIES: List[Tuple[str, Union[str, URIRef], URIRef, str, str, Optional[URIRef]]] = [
    ("kimlik", "Yayin", XSD.string, "kimlik",
     "Yayının dış sistemlerdeki kimliği (örn. dergi makale id).", DCTERMS.identifier),
    ("baslik", "Yayin", RDF.PlainLiteral, "başlık",
     "Yayının başlığı.", DCTERMS.title),
    ("oz", "Yayin", RDF.PlainLiteral, "öz",
     "Yayının özeti.", BIBO.abstract),
    ("anahtarKelimelerMetni", "Yayin", RDF.PlainLiteral, "anahtar kelimeler",
     "Yayının anahtar kelimelerinin metinsel temsili (noktalı virgülle ayrılmış).", None),
    ("sayfaNumarasi", "Yayin", XSD.string, "sayfa numarası",
     "Yayının dergi sayısı içindeki sayfa aralığı.", BIBO.pages),
    ("yayinYili", "Yayin", XSD.integer, "yayın yılı",
     "Yayının yayınlandığı yıl (yalnız yıl).", DCTERMS.date),
    ("dil", "Yayin", XSD.string, "dil",
     "Yayının dili.", DCTERMS.language),
    ("pdfUrl", "Yayin", XSD.anyURI, "PDF URL",
     "Yayının PDF sürümünün web adresi.", SCHEMA.contentUrl),
    ("yayinUrl", "Yayin", XSD.anyURI, "yayın URL",
     "Yayının kendi web sayfasının adresi.", BIBO.uri),
    ("doi", "Yayin", XSD.string, "DOI",
     "Yayının Digital Object Identifier değeri.", BIBO.doi),
    ("yayinlanmaTarihi", "Yayin", XSD.dateTime, "yayınlanma tarihi",
     "Yayının yayınlandığı tam tarih.", DCTERMS.issued),
    ("gonderimTarihi", "Yayin", XSD.dateTime, "gönderim tarihi",
     "Yayının dergiye gönderildiği tarih.", DCTERMS.dateSubmitted),
    ("kabulTarihi", "Yayin", XSD.dateTime, "kabul tarihi",
     "Yayının dergi tarafından kabul edildiği tarih.", DCTERMS.dateAccepted),

    ("yazarAdi", "Yazar", XSD.string, "yazar adı",
     "Yazarın tam adı (ad soyad).", FOAF.name),
    ("orcid", "Yazar", XSD.string, "ORCID",
     "Yazarın ORCID kimliği.", VIVO.orcidId),
    ("profilBaglantisi", "Yazar", XSD.anyURI, "profil bağlantısı",
     "Yazarın dergi platformundaki profil sayfasının adresi.", SCHEMA.url),

    ("yazarSirasi", "Yazarlik", XSD.integer, "yazar sırası",
     "Yazarın belirli bir yayındaki sırası (1, 2, 3 ...).", VIVO.rank),

    ("kurumAdi", "Kurum", RDF.PlainLiteral, "kurum adı",
     "Kurumun tam adı.", FOAF.name),
    ("kurumTuru", "Kurum", RDF.PlainLiteral, "kurum türü",
     "Kurumun türü (üniversite, araştırma merkezi vb.).", None),
    ("ulke", "Kurum", RDF.PlainLiteral, "ülke",
     "Kurumun bulunduğu ülke.", SCHEMA.addressCountry),

    ("dergiAdi", "Dergi", RDF.PlainLiteral, "dergi adı",
     "Derginin tam adı.", DCTERMS.title),
    ("issn", "Dergi", XSD.string, "ISSN",
     "Derginin ISSN numarası.", BIBO.issn),

    ("cilt", "DergiSayisi", XSD.string, "cilt",
     "Dergi sayısının cilt numarası.", BIBO.volume),
    ("sayi", "DergiSayisi", XSD.string, "sayı",
     "Dergi sayısının sayı numarası.", BIBO.issue),
    ("sayiYili", "DergiSayisi", XSD.integer, "sayı yılı",
     "Dergi sayısının yayın yılı.", DCTERMS.date),
]

OBJECT_PROPERTIES: List[Tuple[str, Union[str, URIRef], Union[str, URIRef], str,
                              Optional[URIRef], Optional[str]]] = [
    ("yayininYazari", "Yayin", "Yazar", "yayının yazarı",
     DCTERMS.creator, "yazarinYayini"),
    ("yazarinYayini", "Yazar", "Yayin", "yazarın yayını",
     None, "yayininYazari"),

    ("yayininYazarligi", "Yayin", "Yazarlik", "yayının yazarlığı",
     None, "yazarliginYayini"),
    ("yazarliginYayini", "Yazarlik", "Yayin", "yazarlığın yayını",
     None, "yayininYazarligi"),
    ("yazarliginYazari", "Yazarlik", "Yazar", "yazarlığın yazarı",
     None, "yazarinYazarligi"),
    ("yazarinYazarligi", "Yazar", "Yazarlik", "yazarın yazarlığı",
     None, "yazarliginYazari"),

    ("dergiSayisindaYayinlandi", "Yayin", "DergiSayisi", "dergi sayısında yayınlandı",
     DCTERMS.isPartOf, "sayidakiYayin"),
    ("sayidakiYayin", "DergiSayisi", "Yayin", "sayıdaki yayın",
     None, "dergiSayisindaYayinlandi"),
    ("aitOlduguDergi", "DergiSayisi", "Dergi", "ait olduğu dergi",
     DCTERMS.isPartOf, "dergiSayisi"),
    ("dergiSayisi", "Dergi", "DergiSayisi", "dergi sayısı",
     DCTERMS.hasPart, "aitOlduguDergi"),

    ("yayininDergisi", "Yayin", "Dergi", "yayının dergisi",
     None, "dergininYayini"),
    ("dergininYayini", "Dergi", "Yayin", "derginin yayını",
     None, "yayininDergisi"),

    ("kurumaBaglidir", "Yazar", "Kurum", "kuruma bağlıdır",
     ORG.memberOf, "kurumunYazari"),
    ("kurumunYazari", "Kurum", "Yazar", "kurumun yazarı",
     ORG.hasMember, "kurumaBaglidir"),

    ("birimeBaglidir", "Yazar", ORG.OrganizationalUnit, "birime bağlıdır",
     ORG.memberOf, "biriminYazari"),
    ("biriminYazari", ORG.OrganizationalUnit, "Yazar", "birimin yazarı",
     ORG.hasMember, "birimeBaglidir"),

    ("altBirimiVar", ORG.Organization, ORG.OrganizationalUnit, "alt birimi var",
     ORG.hasUnit, "birimiOlduguKurum"),
    ("birimiOlduguKurum", ORG.OrganizationalUnit, ORG.Organization, "birimi olduğu kurum",
     ORG.unitOf, "altBirimiVar"),

    ("yayininKonusu", "Yayin", "Konu", "yayının konusu",
     DCTERMS.subject, "konudakiYayin"),
    ("konudakiYayin", "Konu", "Yayin", "konudaki yayın",
     None, "yayininKonusu"),
]

OBJECT_PROPERTY_COMMENTS: Dict[str, str] = {
    "kurumaBaglidir": (
        "Yazarın bağlı olduğu ana kurum (üniversite, dernek, kamu kurumu, "
        "araştırma merkezi vb.). Fakülte, enstitü, bölüm gibi alt birim "
        "aidiyeti için birimeBaglidir kullanılır."
    ),
    "kurumunYazari": (
        "Kurumun yazarı; kurumaBaglidir özelliğinin ters yönü. Yalnızca ana "
        "kurum bireylerinden yazarlara işaret eder."
    ),
    "birimeBaglidir": (
        "Yazarın bağlı olduğu en alt örgütsel birim (bölüm, enstitü, meslek "
        "yüksekokulu veya fakülte). Yazarın ana kurum bağı kurumaBaglidir ile "
        "ayrıca verilir; birim bilgisi yoksa bu özellik hiç kullanılmaz."
    ),
    "biriminYazari": (
        "Birimin yazarı; birimeBaglidir özelliğinin ters yönü. Alt birim "
        "bireylerinden yazarlara işaret eder."
    ),
}


class OntologySchemaBuilder:
    """Yayın merkezli ontoloji şemasını (TBox) oluşturur ve kaydeder."""

    def __init__(self) -> None:
        """Grafı ve ad alanı öneklerini hazırlar."""
        self.namespace = Namespace(ONTOLOGY_CONFIG['namespace'])
        self.graph = Graph()

        self.graph.bind("ao", self.namespace)
        self.graph.bind("owl", OWL)
        self.graph.bind("rdfs", RDFS)
        self.graph.bind("xsd", XSD)
        self.graph.bind("skos", SKOS)
        self.graph.bind("dcterms", DCTERMS)
        self.graph.bind("bibo", BIBO)
        self.graph.bind("fabio", FABIO)
        self.graph.bind("foaf", FOAF)
        self.graph.bind("vivo", VIVO)
        self.graph.bind("org", ORG)
        self.graph.bind("schema", SCHEMA)

        self.created_classes: set = set()
        self.created_properties: set = set()


    def _resolve(self, ref: Union[str, URIRef]) -> URIRef:
        """Sınıf adını yerel URI'ye çevirir."""
        if isinstance(ref, URIRef):
            return ref
        return self.namespace[ref]


    def create_classes(self) -> bool:
        """Sınıfları ve alt sınıf aksiyomlarını oluşturur."""
        logger.info("Creating ontology classes (publication-centric)...")
        try:
            for name, meta in CLASS_CATALOG.items():
                class_uri = self.namespace[name]
                self.graph.add((class_uri, RDF.type, OWL.Class))
                self.graph.add((class_uri, RDFS.label,
                                Literal(meta["label"], lang="tr")))
                self.graph.add((class_uri, RDFS.comment,
                                Literal(meta["comment"], lang="tr")))
                eq = meta.get("equivalent_class")
                if isinstance(eq, URIRef):
                    self.graph.add((class_uri, OWL.equivalentClass, eq))
                self.created_classes.add(class_uri)

            for sub, sup in LOCAL_SUBCLASS_AXIOMS:
                self.graph.add((self.namespace[sub], RDFS.subClassOf, self.namespace[sup]))

            for sub, sup in EXTERNAL_SUBCLASS_AXIOMS:
                self.graph.add((self.namespace[sub], RDFS.subClassOf, sup))

            self.graph.add((ORG.OrganizationalUnit, RDFS.subClassOf, ORG.Organization))

            logger.info(
                f"Created {len(CLASS_CATALOG)} classes with "
                f"{len(LOCAL_SUBCLASS_AXIOMS)} local and "
                f"{len(EXTERNAL_SUBCLASS_AXIOMS)} external subClassOf axioms"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to create classes: {e}")
            return False


    def create_datatype_properties(self) -> bool:
        """Veri özelliklerini oluşturur."""
        logger.info("Creating datatype properties...")
        try:
            for name, domain, range_, label, comment, super_prop in DATATYPE_PROPERTIES:
                prop_uri = self.namespace[name]
                self.graph.add((prop_uri, RDF.type, OWL.DatatypeProperty))
                self.graph.add((prop_uri, RDFS.domain, self._resolve(domain)))
                self.graph.add((prop_uri, RDFS.range, range_))
                self.graph.add((prop_uri, RDFS.label, Literal(label, lang="tr")))
                self.graph.add((prop_uri, RDFS.comment, Literal(comment, lang="tr")))
                if isinstance(super_prop, URIRef):
                    self.graph.add((prop_uri, RDFS.subPropertyOf, super_prop))
                self.created_properties.add(prop_uri)

            self.graph.add((SKOS.editorialNote, RDF.type, OWL.AnnotationProperty))
            self.graph.add((SKOS.editorialNote, RDFS.label,
                            Literal("editör notu", lang="tr")))
            self.graph.add((SKOS.editorialNote, RDFS.comment, Literal(
                "Konu bireyinin köken kaydı: etiketin hangi aşamada üretildiği, "
                "yayından çekilen kanıt cümlesi ve ilişki gerekçesi.",
                lang="tr",
            )))

            logger.info(f"Created {len(DATATYPE_PROPERTIES)} datatype properties")
            return True
        except Exception as e:
            logger.error(f"Failed to create datatype properties: {e}")
            return False


    def create_object_properties(self) -> bool:
        """Nesne özelliklerini ve ters özellik aksiyomlarını oluşturur."""
        logger.info("Creating object properties...")
        try:
            for name, domain, range_, label, super_prop, _inv in OBJECT_PROPERTIES:
                prop_uri = self.namespace[name]
                self.graph.add((prop_uri, RDF.type, OWL.ObjectProperty))
                self.graph.add((prop_uri, RDFS.domain, self._resolve(domain)))
                self.graph.add((prop_uri, RDFS.range, self._resolve(range_)))
                self.graph.add((prop_uri, RDFS.label, Literal(label, lang="tr")))
                if name in OBJECT_PROPERTY_COMMENTS:
                    self.graph.add((
                        prop_uri, RDFS.comment,
                        Literal(OBJECT_PROPERTY_COMMENTS[name], lang="tr"),
                    ))
                if isinstance(super_prop, URIRef):
                    self.graph.add((prop_uri, RDFS.subPropertyOf, super_prop))
                self.created_properties.add(prop_uri)

            seen_pairs: set = set()
            for name, _d, _r, _l, _sp, inv in OBJECT_PROPERTIES:
                if not inv:
                    continue
                key = tuple(sorted((name, inv)))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                self.graph.add((self.namespace[name], OWL.inverseOf, self.namespace[inv]))
                self.graph.add((self.namespace[inv], OWL.inverseOf, self.namespace[name]))

            logger.info(
                f"Created {len(OBJECT_PROPERTIES)} object properties and "
                f"{len(seen_pairs)} inverse pairs"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to create object properties: {e}")
            return False


    def add_ontology_metadata(self) -> bool:
        """Ontoloji üst verisini (başlık, sürüm, tarih vb.) ekler."""
        try:
            ontology_uri = URIRef(ONTOLOGY_CONFIG['namespace'].rstrip('#'))

            self.graph.add((ontology_uri, RDF.type, OWL.Ontology))
            self.graph.add((ontology_uri, RDFS.label,
                            Literal("Türkçe Bilimsel Yayın Ontolojisi", lang="tr")))
            self.graph.add((ontology_uri, RDFS.comment, Literal(
                "Türkçe akademik yayınlar için yayın merkezli ontoloji; "
                "BIBO/FaBiO/FOAF/VIVO/ORG/SKOS/DCTERMS/Schema.org ile hizalanmıştır.",
                lang="tr",
            )))
            self.graph.add((ontology_uri, OWL.versionInfo, Literal("2.2")))

            self.graph.add((ontology_uri, DCTERMS.creator,
                            Literal("Ontoloji Geliştirme Ekibi")))
            self.graph.add((ontology_uri, DCTERMS.modified,
                            Literal(datetime.now().strftime("%Y-%m-%d"),
                                    datatype=XSD.date)))

            logger.info("Added ontology metadata")
            return True
        except Exception as e:
            logger.error(f"Failed to add ontology metadata: {e}")
            return False

    def add_constraints(self) -> bool:
        """Çekirdek sınıflara temel kardinalite kısıtlarını ekler."""
        try:
            restriction_author = rdflib.BNode()
            self.graph.add((restriction_author, RDF.type, OWL.Restriction))
            self.graph.add((restriction_author, OWL.onProperty, self.namespace.yazarAdi))
            self.graph.add((restriction_author, OWL.minCardinality,
                            Literal(1, datatype=XSD.integer)))
            self.graph.add((self.namespace.Yazar, RDFS.subClassOf, restriction_author))

            restriction_pub = rdflib.BNode()
            self.graph.add((restriction_pub, RDF.type, OWL.Restriction))
            self.graph.add((restriction_pub, OWL.onProperty, self.namespace.baslik))
            self.graph.add((restriction_pub, OWL.minCardinality,
                            Literal(1, datatype=XSD.integer)))
            self.graph.add((self.namespace.Yayin, RDFS.subClassOf, restriction_pub))

            restriction_rank = rdflib.BNode()
            self.graph.add((restriction_rank, RDF.type, OWL.Restriction))
            self.graph.add((restriction_rank, OWL.onProperty, self.namespace.yazarSirasi))
            self.graph.add((restriction_rank, OWL.minCardinality,
                            Literal(1, datatype=XSD.integer)))
            self.graph.add((self.namespace.Yazarlik, RDFS.subClassOf, restriction_rank))

            self.graph.add((self.namespace.Kurum, OWL.disjointWith, ORG.OrganizationalUnit))

            logger.info("Added ontology constraints")
            return True
        except Exception as e:
            logger.error(f"Failed to add constraints: {e}")
            return False


    def validate_schema(self) -> Tuple[bool, List[str]]:
        """Şemada beklenen sınıf ve özelliklerin doğru tanımlandığını doğrular."""
        issues: List[str] = []

        expected_classes = [
            "Yayin", "ArastirmaMakalesi", "DerlemeMakale", "EditoreMektup",
            "KitapIncelemesi", "Editoryal",
            "Yazar", "Yazarlik",
            "Kurum", "Universite", "Fakulte", "Enstitu", "Bolum",
            "Dergi", "DergiSayisi",
            "Konu",
        ]
        for class_name in expected_classes:
            if self.namespace[class_name] not in self.created_classes:
                issues.append(f"Missing expected class: {class_name}")

        if self.namespace["Makale"] in self.created_classes:
            issues.append("Legacy class 'Makale' is still present; should be removed.")

        for prop in self.created_properties:
            if not any(self.graph.objects(prop, RDFS.domain)):
                issues.append(f"Property {prop} has no domain")
            if not any(self.graph.objects(prop, RDFS.range)):
                issues.append(f"Property {prop} has no range")

        for class_uri in self.created_classes:
            if self._has_circular_subclass(class_uri):
                issues.append(f"Circular subclass relationship detected for {class_uri}")

        return (len(issues) == 0), issues

    def _has_circular_subclass(self, class_uri: URIRef,
                               visited: Optional[set] = None) -> bool:
        """Sınıf hiyerarşisinde döngü olup olmadığını kontrol eder."""
        if visited is None:
            visited = set()
        if class_uri in visited:
            return True
        visited.add(class_uri)
        for superclass in self.graph.objects(class_uri, RDFS.subClassOf):
            if isinstance(superclass, URIRef) and self._has_circular_subclass(
                superclass, visited.copy()
            ):
                return True
        return False


    def save_schema(self, filename: Optional[str] = None) -> bool:
        """Şemayı dosyaya kaydeder."""
        if filename is None:
            filename = FILE_PATHS['schema_file']
        try:
            self.graph.serialize(
                destination=filename,
                format=ONTOLOGY_CONFIG['format'],
            )
            logger.info(f"Schema saved to {filename}")

            stats = {
                "total_triples": len(self.graph),
                "classes": len(self.created_classes),
                "properties": len(self.created_properties),
                "datatype_properties": len([
                    p for p in self.created_properties
                    if (p, RDF.type, OWL.DatatypeProperty) in self.graph
                ]),
                "object_properties": len([
                    p for p in self.created_properties
                    if (p, RDF.type, OWL.ObjectProperty) in self.graph
                ]),
                "alignments": {
                    "fabio_subclass_of": [
                        n for n, sup in EXTERNAL_SUBCLASS_AXIOMS
                        if str(sup).startswith(str(FABIO))
                    ],
                    "bibo_equivalent_classes": [
                        n for n, m in CLASS_CATALOG.items()
                        if isinstance(m.get("equivalent_class"), URIRef)
                        and str(m["equivalent_class"]).startswith(str(BIBO))
                    ],
                },
            }

            stats_filename = filename.replace('.owl', '_istatistikler.json')
            save_json_file(stats, stats_filename)
            return True
        except Exception as e:
            logger.error(f"Failed to save schema: {e}")
            return False


def main() -> None:
    """Şema oluşturma adımını çalıştırır."""
    logger.info("Starting ontology schema creation (publication-centric model)...")

    builder = OntologySchemaBuilder()

    steps = [
        ("Creating classes", builder.create_classes),
        ("Creating datatype properties", builder.create_datatype_properties),
        ("Creating object properties", builder.create_object_properties),
        ("Adding ontology metadata", builder.add_ontology_metadata),
        ("Adding constraints", builder.add_constraints),
    ]

    for step_name, step_func in steps:
        logger.info(f"{step_name}...")
        if not step_func():
            logger.error(f"Failed at step: {step_name}")
            return

    is_valid, issues = builder.validate_schema()
    if not is_valid:
        logger.warning(f"Schema validation found {len(issues)} issues:")
        for issue in issues:
            logger.warning(f"  - {issue}")
    else:
        logger.info("Schema validation passed")

    if builder.save_schema():
        logger.info("Ontology schema creation completed successfully")

        save_run_manifest(
            step_name="owl_sema_olustur",
            input_files=[],
            output_files=[FILE_PATHS['schema_file']],
            counts={
                "total_triples": len(builder.graph),
                "classes": len(builder.created_classes),
                "properties": len(builder.created_properties),
            },
            script="owl_sema_olustur.py",
            notes=(
                "Yayın merkezli TBox şeması; FaBiO/BIBO/FOAF/VIVO/ORG/SKOS hizalı. "
                "DCTERMS.issued sadece tam tarih için; yıl-tipindeki özellikler DCTERMS.date "
                "altında konumlandırıldı. Yayın alt türleri (ArastirmaMakalesi vb.) FaBiO "
                "sınıflarına rdfs:subClassOf ile bağlandı (owl:equivalentClass değil). "
                "Universite sınıfı VIVO.University ile owl:equivalentClass üzerinden eşleştirildi."
            ),
        )

        print("\n=== Ontology Schema Summary (Yayın merkezli) ===")
        print(f"Total triples: {len(builder.graph)}")
        print(f"Classes created: {len(builder.created_classes)}")
        print(f"Properties created: {len(builder.created_properties)}")
        print(f"Output file: {FILE_PATHS['schema_file']}")
    else:
        logger.error("Failed to save ontology schema")


if __name__ == "__main__":
    main()
