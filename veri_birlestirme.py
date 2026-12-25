# veri_birlestirme.py - Yayın verisini konu çıkarımı sonuçlarıyla birleştirir (3. adım).

import pandas as pd
import json
from typing import List, Dict, Any, Optional, Tuple
from itertools import zip_longest
from datetime import datetime
import logging

from config import FILE_PATHS, DATA_CONFIG, get_output_path
from utils import (
    load_json_file, save_json_file, logger,
    normalize_institution, safe_split, validate_required_fields,
    normalize_institution_name, detect_institution_type,
    parse_institution_hierarchy,
)


class DataIntegrator:
    """CSV verisini konu çıkarımı sonuçlarıyla birleştirip doğrulayan sınıf."""

    def __init__(self):
        """Zorunlu sütunları ve ara veri alanlarını hazırlar."""
        self.df_main = None
        self.article_topics = None
        self.alan_uyumsuzluklari: List[Dict[str, Any]] = []
        self.required_columns = ['id', 'title', 'abstract', 'keywords', 'yazarlar',
                                'ORCID', 'kurum', 'source', 'year', 'doi-link',
                                'identifier_url', 'vol', 'issue', 'cit_art_type',
                                'page_no', 'pdf', 'ISSN_tr', 'pub_date',
                                'send_date', 'accept_date', 'country', 'yazar_link']

    def load_data(self) -> bool:
        """Girdi CSV'sini ve konu çıkarımı dosyasını yükler."""
        try:
            self.df_main = pd.read_csv(
                FILE_PATHS['input_csv'],
                sep=DATA_CONFIG['csv_separator'],
                encoding=DATA_CONFIG['encoding']
            )
            logger.info(f"Loaded {len(self.df_main)} rows from main CSV")

            missing_cols = [col for col in self.required_columns if col not in self.df_main.columns]
            if missing_cols:
                logger.warning(f"Missing columns in CSV: {missing_cols}")
                for col in missing_cols:
                    self.df_main[col] = ''

            self.article_topics = load_json_file(FILE_PATHS['article_topics'])
            if not self.article_topics:
                logger.error("Failed to load article topics")
                return False

            logger.info(f"Loaded {len(self.article_topics)} article topics")
            return True

        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return False

    def prepare_topics_dataframe(self) -> pd.DataFrame:
        """Konu verisini birleştirmeye hazırlar."""
        topics_list = []

        for item in self.article_topics:
            if item.get('error') or not item.get('topics'):
                continue

            labels = []
            for topic in item['topics']:
                if isinstance(topic, dict) and 'label' in topic:
                    label = topic['label'].lower().strip()
                    if label:
                        labels.append(label)

            if labels:
                topics_list.append({
                    'id': str(item.get('article_id', '')),
                    'konular': labels
                })

        return pd.DataFrame(topics_list, columns=['id', 'konular'])

    def validate_and_clean_author_data(self, authors: List[str], orcids: List[str], 
                                      institutions: List[str],
                                      countries: Optional[List[str]] = None,
                                      profile_links: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Yazar verisini doğrular ve temizler."""
        cleaned_authors = []
        countries = countries or []
        profile_links = profile_links or []

        for i, (author, orcid, institution, country, profile_link) in enumerate(
            zip_longest(authors, orcids, institutions, countries, profile_links, fillvalue="")
        ):
            if not author or not author.strip():
                continue

            orcid_clean = orcid.strip() if orcid else ""
            if orcid_clean and not self.validate_orcid(orcid_clean):
                logger.warning(f"Invalid ORCID format: {orcid_clean}")
                orcid_clean = ""
            if orcid_clean:
                orcid_clean = orcid_clean.replace("https://orcid.org/", "")
                orcid_clean = orcid_clean.replace("http://orcid.org/", "")

            institution_clean = institution.strip() if institution else ""
            hierarchy = parse_institution_hierarchy(institution_clean)

            if hierarchy["is_null"]:
                normalized_inst = "Bilinmiyor"
            else:
                normalized_inst = hierarchy["ana_kurum"] or "Bilinmiyor"

            author_dict = {
                "sira": i + 1,
                "ad_soyad": author.strip(),
                "orcid": orcid_clean,
                "kurum": {
                    "orijinal_ad": institution_clean,
                    "normalize_ad": normalized_inst,
                    "ana_kurum": hierarchy["ana_kurum"],
                    "universite": hierarchy["universite"],
                    "fakulte": hierarchy["fakulte"],
                    "enstitu": hierarchy["enstitu"],
                    "myo": hierarchy["myo"],
                    "bolum": hierarchy["bolum"],
                    "kurum_turu": hierarchy["kurum_turu"],
                    "is_null": hierarchy["is_null"],
                    "ulke": (country or "").strip() or None,
                },
            }
            link = (profile_link or "").strip()
            if link:
                author_dict["profil_baglantisi"] = link

            cleaned_authors.append(author_dict)

        return cleaned_authors

    def validate_orcid(self, orcid: str) -> bool:
        """ORCID biçimini kontrol eder."""
        if not orcid:
            return False

        orcid = orcid.replace('https://orcid.org/', '')
        orcid = orcid.replace('http://orcid.org/', '')

        parts = orcid.split('-')
        if len(parts) != 4:
            return False

        for part in parts:
            if len(part) != 4 or not part.replace('X', '').isdigit():
                return False

        return True

    def _cell(self, value: Any) -> str:
        """Boş ve NaN hücreleri boş metne çevirir."""
        if value is None or pd.isna(value):
            return ""
        text = str(value).strip()
        return "" if text.lower() == "nan" else text

    def _to_iso_date(self, value: Any) -> str:
        """Kompakt tarihi (GGAAYYYY) YYYY-AA-GG biçimine çevirir."""
        text = self._cell(value)
        if text.endswith(".0") and text[:-2].isdigit():
            text = text[:-2]
        if not text.isdigit() or len(text) not in (7, 8):
            return ""
        if len(text) == 7:
            text = "0" + text
        day, month, year = text[:2], text[2:4], text[4:]
        try:
            datetime(int(year), int(month), int(day))
        except ValueError:
            return ""
        return f"{year}-{month}-{day}"

    def _hizala_yazar_alanlari(
        self,
        makale_id: str,
        authors: List[str],
        alanlar: List[Tuple[str, List[str], str]],
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """Yazar sayısıyla uzunluğu tutmayan yazar alanı listelerini ayıklar."""
        n = len(authors)
        hizali: List[List[str]] = []
        for alan, values, ham_deger in alanlar:
            if values and len(values) != n:
                self.alan_uyumsuzluklari.append({
                    "makale_id": makale_id,
                    "alan": alan,
                    "yazar_sayisi": n,
                    "alan_sayisi": len(values),
                    "ham_deger": ham_deger,
                })
                logger.warning(
                    f"Yazar alan uyumsuz: makale {makale_id}, {alan} "
                    f"({len(values)}/{n})"
                )
                values = []
            hizali.append(values)
        orcids, institutions, profile_links, countries = hizali
        return orcids, institutions, profile_links, countries

    @staticmethod
    def _normalize_author_name(name: str) -> str:
        """Yazar adını karşılaştırma için normalize eder."""
        return " ".join((name or "").lower().split())

    @staticmethod
    def _normalize_orcid(orcid: str) -> str:
        """ORCID değerinden URL önekini kaldırır."""
        text = (orcid or "").strip()
        text = text.replace("https://orcid.org/", "")
        text = text.replace("http://orcid.org/", "")
        return text.strip()

    def _tamamla_orcid_ad_eslesmesi(self, data: List[Dict[str, Any]]) -> None:
        """Boş ORCID'i, aynı adın tek bir ORCID'i varsa tamamlar."""
        orcid_by_name: Dict[str, set] = {}
        for article in data:
            for author in article.get("yazarlar", []):
                orcid = (author.get("orcid") or "").strip()
                if not orcid:
                    continue
                key = self._normalize_author_name(author.get("ad_soyad", ""))
                if not key:
                    continue
                orcid_by_name.setdefault(key, set()).add(orcid)

        for article in data:
            for author in article.get("yazarlar", []):
                if (author.get("orcid") or "").strip():
                    continue
                key = self._normalize_author_name(author.get("ad_soyad", ""))
                orcids = orcid_by_name.get(key)
                if not orcids or len(orcids) != 1:
                    continue
                orcid = next(iter(orcids))
                author["orcid"] = orcid
                author["orcid_kaynagi"] = "ad_eslesmesi"
                self.alan_uyumsuzluklari.append({
                    "makale_id": article.get("makale_id", ""),
                    "ad": author.get("ad_soyad", ""),
                    "orcid": orcid,
                    "islem": "ad_eslesmesi",
                })

    def _ele_orcid(self, data: List[Dict[str, Any]]) -> None:
        """Hizalamada elenen ORCID'leri, boş yazar sayısı tutuyorsa sırayla atar."""
        adlar_by_orcid: Dict[str, set] = {}
        for article in data:
            for author in article.get("yazarlar", []):
                if author.get("orcid_kaynagi"):
                    continue
                orcid = (author.get("orcid") or "").strip()
                ad = self._normalize_author_name(author.get("ad_soyad", ""))
                if not orcid or not ad:
                    continue
                adlar_by_orcid.setdefault(orcid, set()).add(ad)

        for article in data:
            if "_ham_orcidler" not in article:
                continue
            ham = list(article.get("_ham_orcidler") or [])
            atanan = {
                (author.get("orcid") or "").strip()
                for author in article.get("yazarlar", [])
                if (author.get("orcid") or "").strip()
            }
            kalan = [orcid for orcid in ham if orcid not in atanan]
            bos = [
                author for author in article.get("yazarlar", [])
                if not (author.get("orcid") or "").strip()
            ]
            makale_id = article.get("makale_id", "")
            if len(kalan) == 0 and len(bos) == 0:
                continue
            if len(kalan) != len(bos):
                self.alan_uyumsuzluklari.append({
                    "makale_id": makale_id,
                    "islem": "eleme_atlandi",
                    "neden": "sayi_tutmuyor",
                })
                continue
            baska_ada = False
            for orcid, author in zip(kalan, bos):
                hedef = self._normalize_author_name(author.get("ad_soyad", ""))
                bilinen = adlar_by_orcid.get(orcid, set())
                if any(ad != hedef for ad in bilinen):
                    baska_ada = True
                    break
            if baska_ada:
                self.alan_uyumsuzluklari.append({
                    "makale_id": makale_id,
                    "islem": "eleme_atlandi",
                    "neden": "orcid_baska_ada_bagli",
                })
                continue
            for orcid, author in zip(kalan, bos):
                author["orcid"] = orcid
                author["orcid_kaynagi"] = "eleme"
                self.alan_uyumsuzluklari.append({
                    "makale_id": makale_id,
                    "ad": author.get("ad_soyad", ""),
                    "orcid": orcid,
                    "islem": "eleme",
                })

    def process_article(self, row: pd.Series, topics: List[str]) -> Dict[str, Any]:
        """Tek bir yayın satırını işler."""
        authors = safe_split(row.get('yazarlar', ''))
        orcids = safe_split(row.get('ORCID', ''))
        institutions = safe_split(row.get('kurum', ''))
        countries = safe_split(self._cell(row.get('country', '')))
        profile_links = safe_split(self._cell(row.get('yazar_link', '')))
        ham_orcidler = None
        if orcids and len(orcids) != len(authors):
            ham_orcidler = []
            for orcid in orcids:
                normalized = self._normalize_orcid(orcid)
                if normalized:
                    ham_orcidler.append(normalized)
        orcids, institutions, profile_links, countries = self._hizala_yazar_alanlari(
            str(row.get('id', '')),
            authors,
            [
                ("ORCID", orcids, self._cell(row.get('ORCID', ''))),
                ("kurum", institutions, self._cell(row.get('kurum', ''))),
                ("yazar_link", profile_links, self._cell(row.get('yazar_link', ''))),
                ("country", countries, self._cell(row.get('country', ''))),
            ],
        )

        cleaned_authors = self.validate_and_clean_author_data(
            authors, orcids, institutions, countries, profile_links
        )

        keywords = safe_split(row.get('keywords', ''))

        language = self.detect_language(row.get('title', ''), row.get('abstract', ''))

        raw_pub_type = row.get('cit_art_type', '')
        if pd.isna(raw_pub_type):
            raw_pub_type = ''
        article = {
            "makale_id": str(row.get('id', '')),
            "baslik": str(row.get('title', '')),
            "oz": str(row.get('abstract', '')),
            "doi": str(row.get('doi-link', '')),
            "yil": self.parse_year(row.get('year', '')),
            "url": str(row.get('identifier_url', '')),
            "dil": language,
            "yayin_turu": str(raw_pub_type).strip(),
            "konular": topics,
            "anahtar_kelimeler": keywords,
            "page_no": self._cell(row.get('page_no')),
            "pdf": self._cell(row.get('pdf')),
            "pub_date": self._to_iso_date(row.get('pub_date')),
            "send_date": self._to_iso_date(row.get('send_date')),
            "accept_date": self._to_iso_date(row.get('accept_date')),
            "dergi": {
                "ad": str(row.get('source', '')),
                "cilt": str(row.get('vol', '')),
                "sayi": str(row.get('issue', '')),
                "issn": self._cell(row.get('ISSN_tr')),
            },
            "yazarlar": cleaned_authors
        }
        if ham_orcidler is not None:
            article["_ham_orcidler"] = ham_orcidler

        return article

    def detect_language(self, title: str, abstract: str) -> str:
        """Metnin dilini karakter analiziyle tahmin eder."""
        turkish_chars = set('çğıöşüÇĞIÖŞÜ')

        text = f"{title} {abstract}".lower()
        turkish_char_count = sum(1 for char in text if char in turkish_chars)

        if turkish_char_count > 5:
            return "Türkçe"

        return DATA_CONFIG['default_language']

    def parse_year(self, year_value: Any) -> Optional[int]:
        """Yıl değerini tamsayıya çevirir."""
        if pd.isna(year_value):
            return None

        try:
            year = int(float(str(year_value)))
            if 1900 <= year <= 2100:
                return year
            else:
                logger.warning(f"Year out of range: {year}")
                return None
        except (ValueError, TypeError):
            logger.warning(f"Invalid year format: {year_value}")
            return None

    def integrate_data(self) -> List[Dict[str, Any]]:
        """Tüm yayınları birleştirip nihai veri setini oluşturur."""
        self.df_main['id'] = self.df_main['id'].astype(str)
        df_topics = self.prepare_topics_dataframe()

        if df_topics.empty:
            logger.warning(
                "Hiçbir makale için geçerli konu üretilmedi (Step 1 başarısız mı?). "
                "Tüm makaleler boş 'konular' listesiyle ilerleyecek."
            )

        df_merged = pd.merge(self.df_main, df_topics, on='id', how='left')
        df_merged['konular'] = df_merged['konular'].apply(lambda x: x if isinstance(x, list) else [])

        logger.info(f"Merged data: {len(df_merged)} articles")

        final_data = []
        errors = []
        self.alan_uyumsuzluklari = []

        for idx, row in df_merged.iterrows():
            try:
                article = self.process_article(row, row['konular'])

                if self.validate_article(article):
                    final_data.append(article)
                else:
                    errors.append({
                        'makale_id': article['makale_id'],
                        'error': 'Validation failed'
                    })

            except Exception as e:
                logger.error(f"Error processing article at index {idx}: {e}")
                errors.append({
                    'makale_id': str(row.get('id', idx)),
                    'error': str(e)
                })

        logger.info(f"Successfully processed {len(final_data)} articles")
        if errors:
            logger.warning(f"Failed to process {len(errors)} articles")
            save_json_file(errors, 'veri_birlestirme_hatalari.json')

        self._tamamla_orcid_ad_eslesmesi(final_data)
        self._ele_orcid(final_data)
        for article in final_data:
            article.pop("_ham_orcidler", None)
        save_json_file(
            self.alan_uyumsuzluklari,
            get_output_path('yazar_alan_uyumsuzluklari.json'),
        )

        return final_data

    def validate_article(self, article: Dict[str, Any]) -> bool:
        """Yayın kaydının yapısını doğrular."""
        required = ['makale_id', 'baslik', 'yazarlar', 'dergi']
        if not all(field in article for field in required):
            return False

        if not article.get('yazarlar'):
            logger.info(f"Makale {article['makale_id']} yazar bilgisi içermiyor")

        if not article.get('baslik', '').strip():
            logger.warning(f"Article {article['makale_id']} has empty title")
            return False

        return True

    def generate_statistics(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Birleştirilmiş veri için istatistik üretir."""
        stats = {
            'total_articles': len(data),
            'articles_with_topics': sum(1 for a in data if a.get('konular')),
            'articles_with_keywords': sum(1 for a in data if a.get('anahtar_kelimeler')),
            'articles_with_doi': sum(1 for a in data if a.get('doi')),
            'total_authors': sum(len(a.get('yazarlar', [])) for a in data),
            'unique_journals': len(set(a['dergi']['ad'] for a in data if a.get('dergi', {}).get('ad'))),
            'year_distribution': {}
        }

        for article in data:
            year = article.get('yil')
            if year:
                stats['year_distribution'][year] = stats['year_distribution'].get(year, 0) + 1

        return stats


def main():
    """Veri birleştirme adımını çalıştırır."""
    logger.info("Starting data integration process...")

    integrator = DataIntegrator()

    if not integrator.load_data():
        logger.error("Failed to load required data files")
        return

    final_data = integrator.integrate_data()

    if not final_data:
        logger.error("No data was successfully integrated")
        return

    stats = integrator.generate_statistics(final_data)

    output_filename = FILE_PATHS['final_dataset']
    if save_json_file(final_data, output_filename):
        logger.info(f"Saved integrated data to {output_filename}")

    stats_filename = output_filename.replace('.json', '_istatistikler.json')
    if save_json_file(stats, stats_filename):
        logger.info(f"Saved statistics to {stats_filename}")

    print(f"\n=== Integration Summary ===")
    print(f"Total articles: {stats['total_articles']}")
    print(f"Articles with topics: {stats['articles_with_topics']}")
    print(f"Articles with keywords: {stats['articles_with_keywords']}")
    print(f"Total authors: {stats['total_authors']}")
    print(f"Unique journals: {stats['unique_journals']}")

    if final_data:
        print("\n--- Example Article Structure ---")
        example = final_data[0]
        print(json.dumps({
            'makale_id': example['makale_id'],
            'baslik': example['baslik'][:50] + '...' if len(example['baslik']) > 50 else example['baslik'],
            'yazar_sayisi': len(example['yazarlar']),
            'konu_sayisi': len(example['konular'])
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
