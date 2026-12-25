# hiyerarsi_disi_ust_konular.py - Hiyerarşiye bağlı olmayan related kümeleri için üst kavram türetir (6. adım).

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import requests
from networkx.algorithms.community import greedy_modularity_communities
from openai import OpenAI

from config import API_CONFIG, FILE_PATHS, HIERARCHY_REFINEMENT_CONFIG, MODEL_CONFIG
from utils import (
    exponential_backoff,
    load_json_file,
    logger,
    save_json_file,
    save_run_manifest,
    validate_json_response,
)


HIER: Set[str] = {"broader", "narrower"}
DENSITY_SPLIT_THRESHOLD: float = 0.5
DEFAULT_ANCESTOR_DEPTH: int = 4

USE_EVIDENCE: bool = os.environ.get("USE_STEP6_EVIDENCE", "1").strip().lower() not in (
    "0", "false", "no", "off", ""
)
EVIDENCE_MAX_CHARS: int = 220

USE_MULTI_THEME_RECHECK: bool = os.environ.get(
    "USE_MULTI_THEME_RECHECK", "1"
).strip().lower() not in ("0", "false", "no", "off", "")
RECHECK_ACCEPTANCE_RULE: str = "kume_yeniden_degerlendirme"

INVALID_UPPER_CONCEPTS: Set[str] = {
    "groups", "group", "members", "member", "upper_concept", "upper concept",
    "theme_count", "rationale", "none", "null", "yok", "-", "—", "",
}


def tr_lower(text: str) -> str:
    """Metni Türkçe kurallarıyla küçük harfe çevirir (I→ı, İ→i)."""
    return text.replace("I", "ı").replace("İ", "i").lower()

SYSTEM_PROMPT = (
    "Sen kütüphanecilik ve bilgi bilimi (LIS) alanında uzman, "
    "W3C SKOS standartlarına hâkim bir ontoloji mühendisisin. "
    "Anlamsal ilişki çıkarımı ve kontrollü kavram dağarcığı (controlled "
    "vocabulary) oluşturma konusunda deneyimlisin. Cevaplarını SADECE ve "
    "SADECE istenen JSON formatında ver."
)


_client: Optional[OpenAI] = None
_logged_ollama: bool = False


def _get_openai_client() -> OpenAI:
    """OpenAI istemcisini bir kez oluşturur ve sonraki çağrılar için saklar."""
    global _client
    if _client is not None:
        return _client
    try:
        from apikey import OPENAI_API_KEY
    except Exception as exc:
        raise RuntimeError(
            "apikey.py içinde OPENAI_API_KEY tanımlı olmalı."
        ) from exc
    if not OPENAI_API_KEY or OPENAI_API_KEY == "YOUR_API_KEY_HERE":
        raise ValueError("OpenAI API key not properly configured in apikey.py")
    _client = OpenAI(api_key=OPENAI_API_KEY)
    logger.info(
        f"🔵 hiyerarsi_disi_ust_konular | Provider: OpenAI | "
        f"Model: {API_CONFIG.get('model', 'gpt-4o')}"
    )
    return _client


def _call_openai(prompt: str) -> str:
    """İstemi OpenAI'ye gönderir ve yanıt metnini döndürür."""
    client = _get_openai_client()
    response = client.chat.completions.create(
        model=API_CONFIG["model"],
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=API_CONFIG["temperature"],
        timeout=API_CONFIG["timeout"],
    )
    return response.choices[0].message.content or ""


def _call_ollama(prompt: str) -> str:
    """İstemi Ollama sunucusuna gönderir ve yanıt metnini döndürür."""
    global _logged_ollama
    base_url = API_CONFIG.get("ollama_base_url")
    model = API_CONFIG.get("ollama_model")
    url = f"{base_url}/api/chat"
    if not _logged_ollama:
        logger.info(
            f"🟢 hiyerarsi_disi_ust_konular | Provider: Ollama | "
            f"Model: {model} | URL: {base_url}"
        )
        _logged_ollama = True
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": API_CONFIG["temperature"]},
    }
    resp = requests.post(url, json=payload, timeout=API_CONFIG["timeout"])
    resp.raise_for_status()
    data = resp.json()
    return data.get("message", {}).get("content", "")


@exponential_backoff
def call_llm(prompt: str) -> str:
    """Yapılandırmadaki sağlayıcıya göre OpenAI ya da Ollama çağrısı yapar."""
    provider = API_CONFIG.get("provider", "openai")
    try:
        if provider == "ollama":
            return _call_ollama(prompt)
        return _call_openai(prompt)
    except Exception as e:
        logger.error(f"hiyerarsi_disi_ust_konular LLM error ({provider}): {e}")
        raise


def load_evidences(path: str) -> Dict[str, str]:
    """Her etiket için makalelerdeki en uzun bağlam (evidence) cümlesini yükler."""
    data = load_json_file(path) or []
    evidence_map: Dict[str, str] = {}
    for art in data:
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


def _format_evidence(evidence: str) -> str:
    """Bağlam cümlesini tek satıra indirir ve gerekirse kısaltır."""
    ev = " ".join(evidence.split())
    if len(ev) > EVIDENCE_MAX_CHARS:
        ev = ev[: EVIDENCE_MAX_CHARS - 3] + "..."
    return ev


def build_prompt(
    members: List[str],
    internal_relations: List[Dict[str, str]],
    evidences: Optional[Dict[str, str]] = None,
    ancestor_hint: Optional[Dict[str, Any]] = None,
    known_new_uppers: Optional[List[str]] = None,
    placed_context: Optional[List[Tuple[str, List[str]]]] = None,
) -> str:
    """Bir küme için üst kavram önerisi isteyen LLM istemini oluşturur."""
    evidences = evidences or {}
    rel_lines = "\n".join(
        f'  - "{r["a"]}" ~ "{r["b"]}": {r.get("rationale", "")}'
        for r in internal_relations
    )
    member_lines: List[str] = []
    has_evidence = False
    for idx, m in enumerate(members, 1):
        ev = evidences.get(m.strip().lower(), "")
        if ev:
            has_evidence = True
            member_lines.append(f'  {idx}. "{m}"  ⟶ bağlam: "{_format_evidence(ev)}"')
        else:
            member_lines.append(f'  {idx}. "{m}"')
    members_block = "\n".join(member_lines)
    hint_block = ""
    if ancestor_hint and ancestor_hint.get("label"):
        under = ", ".join(f'"{m}"' for m in ancestor_hint.get("under", [])) or "(yok)"
        hint_block = (
            "\n# MEVCUT HİYERARŞİDEN ADAY ÜST KAVRAM\n"
            f'Kümedeki şu üyeler mevcut hiyerarşide zaten "{ancestor_hint["label"]}" '
            f"kavramının altında: {under}.\n"
            f'"{ancestor_hint["label"]}" diğer üyeler için de üst kavram olabilir; ANCAK '
            "yalnızca IS-A testi o üye için ayrıca geçiyorsa kullan (upper_concept alanına "
            "aynen yaz). Geçmiyorsa bu adayı kullanma.\n"
        )
    placed_block = ""
    if placed_context:
        lines_pc: List[str] = []
        for pm, parents in placed_context:
            ups = ", ".join(f'"{u}"' for u in parents) if parents else "(kendisi en üst düzeyde)"
            lines_pc.append(f'  - "{pm}"  (mevcut üst kavramı: {ups})')
        placed_block = (
            "\n# BAĞLAM: KÜMEDE HİYERARŞİDE ZATEN YERİ OLAN BAŞLIKLAR\n"
            "Aşağıdaki başlıklar yukarıdaki başlıklarla ilişkili olarak işaretlenmiş ama "
            "hiyerarşide zaten bir yere sahip. Bunlar YERLEŞTİRİLMEYECEK; \"members\" "
            "alanına YAZMA. Ancak bu başlıklar ve parantez içindeki üst kavramları, "
            "yukarıdaki başlıklar için ADAY ÜST KAVRAMDIR: IS-A testi geçiyorsa "
            "upper_concept alanına AYNEN yaz (is_existing_member=true).\n"
            + "\n".join(lines_pc) + "\n"
        )
    known_block = ""
    if known_new_uppers:
        listed = "\n".join(f'  - "{u}"' for u in known_new_uppers[:100])
        known_block = (
            "\n# BU ÇALIŞMADA DAHA ÖNCE ÜRETİLEN YENİ ÜST KAVRAMLAR\n"
            "Yeni bir üst kavram (b) önermen gerekirse önce bu listeye bak; AYNI kavramı "
            "karşılayan bir kavram varsa (eş anlamlı ya da farklı ifade edilmiş olsa bile) "
            "yenisini üretme, listedekini AYNEN kullan:\n"
            f"{listed}\n"
        )
    evidence_note = (
        "\nHer başlığın yanında, başlığın kaynak akademik metinden alınmış kısa bağlam "
        "cümlesi (evidence) verilmiştir; tema ayrımında ve üst kavram seçiminde bu "
        "bağlamı AKTİF KULLAN. Bağlam, başlığın metinde hangi anlamda kullanıldığını gösterir."
        if has_evidence else ""
    )
    return f"""# ROL
Sen W3C SKOS ve kütüphane/bilgi bilimi (LIS) konusunda uzman bir ontoloji mühendisisin.

# BAĞLAM
Aşağıdaki konu başlıkları, bir makale derlemesinde BİRBİRİYLE İLİŞKİLİ (associative/related)
olarak işaretlenmiş ama henüz bir üst kavrama (broader) bağlanmamış bir KÜME oluşturuyor.
Aralarındaki ilişki gerekçeleri de verilmiştir. İlişkili olmak, hiyerarşi demek değildir.{evidence_note}

# KÜME (başlık + bağlam)
{members_block}

# İÇ İLİŞKİLER VE GEREKÇELERİ
{rel_lines if rel_lines else "  (iç gerekçe verisi yok)"}
{hint_block}{placed_block}{known_block}
# GÖREV (İKİ AŞAMA)
1. AŞAMA A — Bu küme anlamsal olarak TEK bir tema mı, yoksa BİRDEN ÇOK tema mı içeriyor?
2. AŞAMA B — Eğer TEK temaysa, kümenin üyelerini altında toplayabilecek üst kavramı belirle:
   (a) Kümedeki bir üye, diğer üyelerin HER BİRİ için IS-A testini geçiyorsa onu seç
       (is_existing_member=true).
   (b) Böyle bir üye yoksa, LIS literatüründe yerleşik 2-4 kelimelik standart bir üst
       kavram öner (is_existing_member=false).
   (c) Hiçbiri uygun değilse o üyeler için grup YAZMA (hiç uygun grup yoksa "groups"
       boş liste olur). "upper_concept" alanına asla "groups" gibi alan adları yazma.
       Zorla üst kavram atamaktansa üst kavram atamamak tercih edilir.
   Eğer ÇOK temaysa kümeyi tutarlı alt-gruplara böl ve her alt-grup için aynı (a)/(b)/(c)
   kurallarını uygula.

# KURALLAR
- IS-A testi: Gruptaki her üye için "<üye>, <üst kavram>ın bir türü / alt alanı /
  özel bir uygulamasıdır" cümlesi doğru olmalı. Bu cümle doğru değilse o üye o gruba
  girmez.
- Birlikte anılmak, aynı makalede ele alınmak, araç-amaç, süreç-ürün, neden-sonuç,
  bağlam-uygulama ilişkileri hiyerarşi DEĞİLDİR (örn. "bilgi teknolojileri" ile
  "dijital kütüphaneler" ilişkilidir; ama dijital kütüphane bir kütüphane türüdür,
  bilgi teknolojisi türü değildir).
- Bir üyenin adı diğerinin adını içeriyorsa (örn. "toplumsal etkileşim" /
  "çevrimiçi toplumsal etkileşim"), kısa ve yalın olan daha geneldir; tersini seçme.
- Yalnızca yazımı farklı olan aynı kavramlar (tekil/çoğul, bitişik/ayrı yazım,
  "ve" bağlacı, şapka) birbirinin üst kavramı yapılmaz.
- Üst kavram kümedeki üyelerden DAHA GENEL olmalı; (a) durumunda üyelerden biri
  olabilir, (b) durumunda üyelerle BİREBİR aynı olmamalı.
- Kişi/kurum/yer adı kullanma; genel kavram kullan.
- Uydurma yapma; her grup için kısa rationale (1 cümle) ver.
- Çıktıdaki "members" alanı SADECE kümeden seçilen üyeleri, listede tırnak içinde
  yazıldığı biçimiyle (bağlam cümlesi olmadan) içermeli.

# ÇIKTI (SADECE JSON, başka açıklama YOK)
{{
  "theme_count": "single" | "multiple",
  "groups": [
    {{
      "upper_concept": "<üst kavram>",
      "is_existing_member": true | false,
      "members": ["<kümeden bu gruba ait üyeler>"],
      "rationale": "<kısa gerekçe>"
    }}
  ]
}}
"""


def load_and_build(
    path: str,
) -> Tuple[
    Dict[str, Any],
    List[Dict[str, Any]],
    Set[str],
    Dict[str, Set[str]],
    Set[str],
    nx.Graph,
    Dict[frozenset, str],
]:
    """İlişki dosyasını yükler ve yalnızca related kenarlarından oluşan grafı kurar."""
    data = load_json_file(path)
    if not data:
        raise FileNotFoundError(f"Ontology data file not found or empty: {path}")

    rels: List[Dict[str, Any]] = data.get("relationships", []) or []
    labels: Set[str] = set(data.get("labels", []) or [])

    parent_of: Dict[str, Set[str]] = defaultdict(set)
    hier_nodes: Set[str] = set()
    for r in rels:
        rtype = r.get("type")
        if rtype == "broader":
            gen, spec = r.get("source"), r.get("target")
        elif rtype == "narrower":
            gen, spec = r.get("target"), r.get("source")
        else:
            continue
        if not gen or not spec:
            continue
        parent_of[spec].add(gen)
        hier_nodes.add(gen)
        hier_nodes.add(spec)

    pair_types: Dict[frozenset, Set[str]] = defaultdict(set)
    for r in rels:
        s, t = r.get("source"), r.get("target")
        if not s or not t:
            continue
        pair_types[frozenset((s, t))].add(r.get("type", ""))

    graph = nx.Graph()
    edge_rationale: Dict[frozenset, str] = {}
    for r in rels:
        if r.get("type") != "related":
            continue
        s, t = r.get("source"), r.get("target")
        if not s or not t or s == t:
            continue
        pair_key = frozenset((s, t))
        if pair_types[pair_key] & HIER:
            continue
        graph.add_edge(s, t)
        edge_rationale[pair_key] = r.get("rationale", "")

    return data, rels, labels, parent_of, hier_nodes, graph, edge_rationale


def ancestors(parent_of: Dict[str, Set[str]], node: str, depth: int = DEFAULT_ANCESTOR_DEPTH) -> Set[str]:
    """Bir düğümün hiyerarşideki tüm üst kavramlarını (geçişli) döndürür."""
    seen: Set[str] = set()
    stack: List[str] = list(parent_of.get(node, set()))
    while stack and depth > 0:
        nxt: List[str] = []
        for p in stack:
            if p not in seen:
                seen.add(p)
                nxt.extend(parent_of.get(p, set()))
        stack = nxt
        depth -= 1
    return seen


def density(graph: nx.Graph, members: List[str]) -> float:
    """Verilen üyelerden oluşan alt grafın kenar yoğunluğunu hesaplar."""
    n = len(members)
    if n < 2:
        return 0.0
    return 2 * graph.subgraph(members).number_of_edges() / (n * (n - 1))


def subcluster(graph: nx.Graph) -> List[List[str]]:
    """Bağlı bileşenleri yoğunluk testine göre alt kümelere böler."""
    out: List[List[str]] = []
    for comp in nx.connected_components(graph):
        comp_list = list(comp)
        if len(comp_list) < 3 or density(graph, comp_list) >= DENSITY_SPLIT_THRESHOLD:
            out.append(comp_list)
            continue
        sub = graph.subgraph(comp_list)
        comms = [list(c) for c in greedy_modularity_communities(sub) if len(c) >= 2]
        out.extend(comms if comms else [comp_list])
    return [c for c in out if len(c) >= 2]


def shared_ancestor(
    parent_of: Dict[str, Set[str]],
    members: List[str],
    most_specific: bool = True,
) -> Optional[str]:
    """Küme üyelerinin hiyerarşideki ortak üst kavramını bulur."""
    anc_sets = [ancestors(parent_of, m) for m in members]
    anc_sets = [a for a in anc_sets if a]
    if len(anc_sets) >= max(2, len(members) // 2):
        common = set.intersection(*anc_sets) if anc_sets else set()
        if common:
            if most_specific:
                return sorted(common, key=lambda x: (-len(ancestors(parent_of, x)), x))[0]
            return sorted(common, key=lambda x: len(ancestors(parent_of, x)))[0]
    return None


def _parse_llm_response(raw: str) -> Optional[Dict[str, Any]]:
    """LLM yanıtını JSON'a çevirir; geçersizse None döndürür."""
    if not raw:
        return None
    parsed = validate_json_response(raw)
    if isinstance(parsed, dict):
        return parsed
    cleaned = raw.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def build_recheck_prompt(
    members: List[str],
    candidates: List[str],
    evidences: Optional[Dict[str, str]] = None,
) -> str:
    """Küme üyelerini önerilen tüm üst kavramlarla yeniden değerlendiren istemi oluşturur."""
    evidences = evidences or {}
    member_lines: List[str] = []
    for idx, m in enumerate(members, 1):
        ev = evidences.get(m.strip().lower(), "")
        if ev:
            member_lines.append(f'  {idx}. "{m}"  ⟶ bağlam: "{_format_evidence(ev)}"')
        else:
            member_lines.append(f'  {idx}. "{m}"')
    cand_lines = "\n".join(f'  - "{c}"' for c in candidates)
    return f"""# ROL
Sen W3C SKOS ve kütüphane/bilgi bilimi (LIS) konusunda uzman bir ontoloji mühendisisin.

# BAĞLAM
Aşağıdaki konu başlıkları birbiriyle ilişkili (related) bir KÜME oluşturuyor ve bu küme
için birkaç ADAY ÜST KAVRAM önerilmiş. Her başlığın yanında kaynak akademik metinden
alınmış bağlam cümlesi (varsa) verilmiştir; kararlarında bu bağlamı kullan.

# KÜME ÜYELERİ (başlık + bağlam)
{chr(10).join(member_lines)}

# ADAY ÜST KAVRAMLAR
{cand_lines}

# GÖREV
Kümedeki HER üye için, aday üst kavramlardan hangisinin (veya hangilerinin) o üyenin
üst kavramı (skos:broader) olmaya uygun olduğuna karar ver.

# KARAR KURALI
- Bir aday ancak şu cümle doğruysa seçilir:
  "<üye>, <aday>ın bir türü veya alt alanıdır."
- Şu durumlarda aday SEÇİLMEZ:
  * üye, adayın bir yönü, parçası, bileşeni, ölçütü, ilkesi, etiği, politikası,
    aracı, yöntemi, programı, kampanyası veya algısıysa;
  * üye ile aday aynı alanın iki ayrı (kardeş) kavramıysa;
  * üye ile aday eş anlamlıysa ya da yalnızca yazımı farklıysa;
  * iki kavram yalnızca konu olarak ilişkiliyse veya birlikte anılıyorsa;
  * aday, üyeden daha özel bir kavramsa (ters yön);
  * üye bir nesne/belge, aday bir süreç/etkinlik ise (veya tersi).
- Bir üye için birden fazla aday ancak HER biri yukarıdaki cümleyi ayrı ayrı
  geçiyorsa seçilebilir.
- Hiçbir aday uygun değilse o üye için boş liste döndür. Zorla üst kavram
  atamaktansa atamamak tercih edilir.
- Bir üye kendi üst kavramı olamaz; bir üye aday listesinde de geçiyorsa onu
  kendisine atama.
- Üye ve aday adlarını listede yazıldığı biçimiyle (bağlam olmadan) kullan.

# ÇIKTI (SADECE JSON, başka açıklama YOK)
{{
  "atamalar": [
    {{"uye": "<üye>", "ust_kavramlar": ["<aday>", ...], "gerekce": "<kısa gerekçe>"}}
  ]
}}
"""


def run_cluster_recheck(
    members: List[str],
    candidates: List[str],
    evidences: Dict[str, str],
) -> Optional[Dict[str, Tuple[List[str], str]]]:
    """Kümenin yeniden değerlendirme çağrısını yapar; başarısızsa None döndürür."""
    raw = call_llm(build_recheck_prompt(members, candidates, evidences))
    parsed = _parse_llm_response(raw)
    if not isinstance(parsed, dict):
        return None
    member_set = set(members)
    cand_set = set(candidates)
    result: Dict[str, Tuple[List[str], str]] = {}
    for item in parsed.get("atamalar") or []:
        if not isinstance(item, dict):
            continue
        uye = (item.get("uye") or "").strip()
        if uye not in member_set:
            continue
        chosen: List[str] = []
        for c in item.get("ust_kavramlar") or []:
            if not isinstance(c, str):
                continue
            c = c.strip()
            if c in cand_set and c != uye and c not in chosen:
                chosen.append(c)
        result[uye] = (chosen, (item.get("gerekce") or "").strip())
    return result or None


def _lexical_key(text: str) -> str:
    """Etiketin yazımsal eşleme anahtarını üretir."""
    t = tr_lower(text or "")
    t = t.replace("â", "a").replace("î", "i").replace("û", "u")
    t = "".join(ch if ch.isalnum() else " " for ch in t)
    t = " ".join(w for w in t.split() if w != "ve")
    return t.replace(" ", "")


class NewUpperResolver:
    """LLM'in önerdiği yeni üst kavramı mevcut etiketlerle ya da daha önce üretilmiş yeni kavramlarla eşler."""

    def __init__(self, labels: Set[str], threshold: float):
        """Etiket havuzunu ve yazımsal eşleme tablolarını hazırlar."""
        self.labels = set(labels)
        self.threshold = float(threshold)
        self.label_list = sorted(self.labels)
        self.key_to_label: Dict[str, str] = {}
        for lbl in self.label_list:
            self.key_to_label.setdefault(_lexical_key(lbl), lbl)
        self.new_uppers: List[str] = []
        self.key_to_new: Dict[str, str] = {}
        self._model = None
        self._label_vecs = None
        self._new_vecs: List[Any] = []
        self._embedding_ok: Optional[bool] = None

    def _ensure_embeddings(self) -> bool:
        """Embedding modelini ilk ihtiyaçta yükler; yüklenemezse False döndürür."""
        if self._embedding_ok is not None:
            return self._embedding_ok
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
            self._np = np
            self._model = SentenceTransformer(
                MODEL_CONFIG["sentence_transformer"], device=MODEL_CONFIG["device"]
            )
            vecs = self._model.encode(self.label_list, batch_size=32, show_progress_bar=False)
            self._label_vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            self._embedding_ok = True
        except Exception as exc:
            logger.warning(f"Tekilleştirme: embedding modeli yüklenemedi, yalnız yazımsal eşleme ({exc})")
            self._embedding_ok = False
        return self._embedding_ok

    def _encode(self, text: str):
        """Metnin birim uzunluğa normalize edilmiş embedding vektörünü döndürür."""
        v = self._model.encode([text], show_progress_bar=False)[0]
        return v / max(float(self._np.linalg.norm(v)), 1e-12)

    def resolve(self, up: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Önerilen üst kavramı yazımsal ya da anlamsal olarak eşleşen etiketle değiştirir."""
        if up in self.labels or up in self.key_to_new.values():
            return up, None
        key = _lexical_key(up)
        if key in self.key_to_label:
            return self.key_to_label[key], {"onerilen": up, "yontem": "yazimsal", "eslesen": self.key_to_label[key]}
        if key in self.key_to_new:
            return self.key_to_new[key], {"onerilen": up, "yontem": "yazimsal", "eslesen": self.key_to_new[key]}
        if not self._ensure_embeddings():
            return up, None
        v = self._encode(up)
        best_label, best_sim = None, -1.0
        if self._label_vecs is not None and len(self.label_list):
            sims = self._label_vecs @ v
            i = int(sims.argmax())
            best_label, best_sim = self.label_list[i], float(sims[i])
        for nu, nv in zip(self.new_uppers, self._new_vecs):
            sim = float(nv @ v)
            if sim > best_sim:
                best_label, best_sim = nu, sim
        if best_label is not None and best_sim >= self.threshold:
            return best_label, {
                "onerilen": up, "yontem": "embedding", "eslesen": best_label,
                "cosine": round(best_sim, 4),
            }
        return up, None

    def register(self, up: str) -> None:
        """Yeni üst kavramı sonraki eşlemelerde kullanılmak üzere kaydeder."""
        if up in self.labels or up in self.key_to_new.values():
            return
        self.new_uppers.append(up)
        self.key_to_new[_lexical_key(up)] = up
        if self._embedding_ok:
            self._new_vecs.append(self._encode(up))


def _reaches(parents: Dict[str, Set[str]], start: str, goal: str) -> bool:
    """Bir kavramdan yukarı doğru yürüyerek hedef kavrama ulaşılıp ulaşılmadığını kontrol eder."""
    seen: Set[str] = set()
    stack = [start]
    while stack:
        n = stack.pop()
        if n == goal:
            return True
        if n in seen:
            continue
        seen.add(n)
        stack.extend(parents.get(n, ()))
    return False


def build_second_layer_prompt(
    batch: List[Tuple[str, List[str]]], targets: List[str]
) -> str:
    """Ebeveynsiz yeni üst kavramları mevcut hiyerarşiye bağlamak için istem oluşturur."""
    items = []
    for i, (u, children) in enumerate(batch, 1):
        ch = ", ".join(f'"{c}"' for c in children[:8]) or "-"
        items.append(f'  [{i}] "{u}"  (alt kavramları: {ch})')
    target_lines = "\n".join(f'  - "{t}"' for t in targets)
    return f"""# ROL
Sen W3C SKOS ve kütüphane/bilgi bilimi (LIS) konusunda uzman bir ontoloji mühendisisin.

# BAĞLAM
Aşağıdaki "YENİ ÜST KAVRAMLAR" bu çalışmada ilişkili konu kümelerinden türetildi ve
henüz hiçbir üst kavrama bağlı değil. Parantez içinde altlarına bağlanmış kavramlar
anlamlarını anlaman için verilmiştir.

# YENİ ÜST KAVRAMLAR
{chr(10).join(items)}

# HEDEF ÜST KAVRAMLAR (yalnızca bu listeden seçilebilir)
{target_lines}

# GÖREV
Her yeni üst kavram için, hedef listesinden onun DOĞRUDAN üst kavramı
(skos:broader) olmaya uygun EN ÖZEL hedefi seç. Uygun hedef yoksa boş bırak.

# KARAR KURALI
- Bir hedef ancak "<yeni kavram>, <hedef>in bir türü veya alt alanıdır" cümlesi
  doğruysa seçilir.
- Hedef, yeni kavramın yönü, parçası, ölçütü, aracı, yöntemi, kurumu, etkinliği
  veya kardeşiyse SEÇİLMEZ; farklı türden kavramlar (kurum ↔ hizmet, kişi ↔ kurum,
  süreç ↔ nesne, disiplin ↔ kurum) birbirine bağlanmaz.
- Eş anlamlı ya da yalnızca yazımı farklı bir hedefe bağlama.
- Birden çok hedef uygunsa en özel olanı seç. Zorla bağlamaktansa boş bırakmak
  tercih edilir.
- "ust_kavram" alanına hedefi listede yazıldığı biçimiyle yaz; uygun yoksa "" yaz.

# ÇIKTI (SADECE JSON)
{{"baglantilar": [{{"no": 1, "ust_kavram": "<hedef veya boş>", "gerekce": "<kısa gerekçe>"}}]}}
"""


def run_second_layer(
    derived: List[Dict[str, Any]],
    parent_of: Dict[str, Set[str]],
    labels: Set[str],
    upper_concept_labels: List[str],
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Ebeveynsiz yeni üst kavramları mevcut hiyerarşiye bağlar."""
    stats: Counter = Counter()
    hier_conf = {"existing_parent", "llm_existing_label", "approved_new_concept"}
    new_uppers = sorted({
        d["source"] for d in derived
        if d.get("type") == "broader" and d.get("confidence") == "approved_new_concept"
    })
    if not new_uppers:
        return [], stats

    parents: Dict[str, Set[str]] = defaultdict(set)
    for spec, gens in parent_of.items():
        parents[spec].update(gens)
    children: Dict[str, Set[str]] = defaultdict(set)
    for d in derived:
        if d.get("type") == "broader" and d.get("confidence") in hier_conf:
            parents[d["target"]].add(d["source"])
    for spec, gens in parents.items():
        for g in gens:
            children[g].add(spec)

    floating = [u for u in new_uppers if not parents.get(u)]
    stats["yeni_ust_kavram"] = len(new_uppers)
    stats["ebeveynsiz"] = len(floating)
    if not floating:
        return [], stats

    hubs = {g for g, ch in children.items() if len(ch) >= 2}
    target_set = (set(upper_concept_labels or []) | hubs | set(new_uppers)) & (labels | set(new_uppers))
    targets = sorted(target_set)
    stats["hedef_sayisi"] = len(targets)

    batch_size = int(HIERARCHY_REFINEMENT_CONFIG.get("second_layer_batch_size", 25))
    records: List[Dict[str, Any]] = []
    for i in range(0, len(floating), batch_size):
        batch = [(u, sorted(children.get(u, set()))) for u in floating[i:i + batch_size]]
        try:
            raw = call_llm(build_second_layer_prompt(batch, targets))
            stats["llm_cagrisi"] += 1
        except Exception as exc:
            stats["llm_hatasi"] += 1
            logger.error(f"İkinci katman çağrısı başarısız: {exc}")
            continue
        parsed = _parse_llm_response(raw)
        if not isinstance(parsed, dict):
            stats["llm_hatasi"] += 1
            continue
        for item in parsed.get("baglantilar") or []:
            if not isinstance(item, dict):
                continue
            try:
                no = int(item.get("no"))
            except (TypeError, ValueError):
                continue
            if not (1 <= no <= len(batch)):
                continue
            u = batch[no - 1][0]
            tgt = (item.get("ust_kavram") or "").strip()
            if not tgt:
                stats["bos_birakildi"] += 1
                continue
            if tgt not in target_set:
                tl = tr_lower(tgt)
                tgt = tl if tl in target_set else ""
            if not tgt or tgt == u:
                stats["gecersiz_hedef"] += 1
                continue
            if _reaches(parents, tgt, u):
                stats["dongu"] += 1
                continue
            parents[u].add(tgt)
            records.append({
                "source": tgt,
                "type": "broader",
                "target": u,
                "rationale": (item.get("gerekce") or "").strip(),
                "confidence": "second_layer",
                "kabul_kurali": "ikinci_katman",
            })
            stats["baglandi"] += 1
        time.sleep(API_CONFIG.get("initial_delay", 1.0))
    logger.info(f"İkinci katman: {dict(stats)}")
    return records, stats


def _parse_args() -> argparse.Namespace:
    """Komut satırı argümanlarını okur."""
    parser = argparse.ArgumentParser(
        description=(
            "Associative (related) kümelerden üst kavram türetir. "
            "Girdi config.FILE_PATHS['ontology_data'], çıktı "
            "FILE_PATHS['derived_relationships'] ve FILE_PATHS['new_concepts_review']."
        )
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Opsiyonel: girdi dosyası yolu (varsayılan FILE_PATHS['ontology_data']).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="LLM çağrısı yapma; sadece grafı kur ve alt-kümeleri logla.",
    )
    return parser.parse_args()


def main() -> None:
    """Öksüz related kümelerinden üst kavram türetme adımını çalıştırır."""
    args = _parse_args()
    input_path = args.input or FILE_PATHS["ontology_data"]
    derived_path = FILE_PATHS["derived_relationships"]
    review_path = FILE_PATHS["new_concepts_review"]
    use_llm = not args.no_llm

    logger.info(f"hiyerarsi_disi_ust_konular başlıyor (input={input_path}, llm={use_llm})")

    try:
        data, rels, labels, parent_of, hier_nodes, graph, edge_rationale = load_and_build(input_path)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        return

    evidence_path = FILE_PATHS.get("article_topics")
    evidences: Dict[str, str] = {}
    if USE_EVIDENCE and evidence_path:
        evidences = load_evidences(evidence_path)
        logger.info(f"Evidence yüklendi: {len(evidences)} etiket ({evidence_path})")
        if not evidences:
            logger.warning("Evidence bulunamadı; istem bağlam cümlesi olmadan çalışacak.")
    else:
        logger.info("Evidence kapalı (USE_STEP6_EVIDENCE=0); istem bağlamsız çalışacak.")
    graph_nodes = list(graph.nodes())
    nodes_with_evidence = sum(1 for n in graph_nodes if n.strip().lower() in evidences)
    if graph_nodes:
        logger.info(
            f"Evidence kapsamı: {nodes_with_evidence}/{len(graph_nodes)} related-graf düğümü"
        )

    logger.info(
        f"related-only graf: {graph.number_of_nodes()} düğüm, "
        f"{graph.number_of_edges()} kenar | "
        f"ham bağlı bileşen: {nx.number_connected_components(graph)}"
    )

    clusters = subcluster(graph)
    logger.info(f"{len(clusters)} alt-küme bulundu (yoğunluk-aware)")

    cfg = HIERARCHY_REFINEMENT_CONFIG
    most_specific = bool(cfg.get("shared_ancestor_fix", True))
    ep_mode = "auto" if cfg.get("existing_parent_mode", "llm") == "auto" else "llm"
    orphans_only = bool(cfg.get("step6_orphans_only", False))
    upper_set: Set[str] = set(data.get("upper_concept_labels") or [])
    has_parent: Set[str] = {n for n, ps in parent_of.items() if ps}

    def is_orphan(label: str) -> bool:
        """Etiketin ebeveyni olmayan ve üst kavram listesinde bulunmayan bir etiket olup olmadığını kontrol eder."""
        return label not in has_parent and label not in upper_set

    resolver: Optional[NewUpperResolver] = (
        NewUpperResolver(labels, cfg.get("new_upper_dedupe_threshold", 0.92))
        if (use_llm and cfg.get("dedupe_new_uppers")) else None
    )
    dedupe_map: Dict[str, Dict[str, Any]] = {}
    refine_stats: Counter = Counter()
    logger.info(
        f"İyileştirme ayarları: shared_ancestor_fix={most_specific}, "
        f"existing_parent_mode={ep_mode}, dedupe_new_uppers={resolver is not None}, "
        f"second_layer={bool(cfg.get('second_layer'))}, step6_orphans_only={orphans_only}"
    )
    if orphans_only:
        gn = list(graph.nodes())
        refine_stats["oksuz.graf_oksuz"] = sum(1 for n in gn if is_orphan(n))
        refine_stats["oksuz.graf_ebeveynli"] = sum(1 for n in gn if n in has_parent)
        refine_stats["oksuz.graf_ust_kavram_kok"] = sum(
            1 for n in gn if n in upper_set and n not in has_parent
        )
        refine_stats["oksuz.graf_oksuz_kok"] = sum(
            1 for n in gn if is_orphan(n) and n in hier_nodes
        )
        logger.info(
            f"Öksüz filtresi açık: related grafındaki {len(gn)} etiketin "
            f"{refine_stats['oksuz.graf_oksuz']}'i öksüz (yalnız bunlara üst kavram atanır; "
            f"{refine_stats['oksuz.graf_oksuz_kok']}'i çocuklu kök)"
        )

    derived: List[Dict[str, Any]] = []
    review: List[Dict[str, Any]] = []
    needs_llm: List[Dict[str, Any]] = []
    llm_called = 0
    llm_errors = 0
    invalid_upper_skipped = 0
    recheck_stats: Counter = Counter()

    for sc in clusters:
        sc_sorted = sorted(sc)
        scset = set(sc_sorted)
        dedupe_map = {}
        internal: List[Dict[str, str]] = []
        for m in sc_sorted:
            for nb in graph[m]:
                if nb in scset and m < nb:
                    internal.append({
                        "a": m,
                        "b": nb,
                        "rationale": edge_rationale.get(frozenset((m, nb)), ""),
                    })

        targets: List[str] = sc_sorted
        placed_context: Optional[List[Tuple[str, List[str]]]] = None
        if orphans_only:
            targets = [m for m in sc_sorted if is_orphan(m)]
            placed = [m for m in sc_sorted if not is_orphan(m)]
            if not targets:
                refine_stats["oksuz.kume_atlandi_oksuz_yok"] += 1
                continue
            refine_stats["oksuz.kume_islendi"] += 1
            refine_stats["oksuz.oksuz_uye"] += len(targets)
            refine_stats["oksuz.baglam_uye"] += len(placed)
            placed_context = [(m, sorted(parent_of.get(m, set()))) for m in placed] or None
            tset = set(targets)
            internal = [r for r in internal if r["a"] in tset or r["b"] in tset]
        target_set = set(targets)

        anc = shared_ancestor(parent_of, sc_sorted, most_specific=most_specific)
        ancestor_hint: Optional[Dict[str, Any]] = None
        if anc and orphans_only and ep_mode == "llm":
            anc = None
        if anc and ep_mode == "llm":
            pending = [
                m for m in sc_sorted
                if m != anc and anc not in ancestors(parent_of, m)
            ]
            if not pending:
                refine_stats["ortak_ata_tum_uyeler_zaten_altinda"] += 1
                continue
            ancestor_hint = {
                "label": anc,
                "under": [m for m in sc_sorted if m != anc and m not in pending],
            }
            refine_stats["ortak_ata_llm_ipucu"] += 1
            anc = None
        if anc:
            for m in targets:
                if m == anc:
                    continue
                if anc in ancestors(parent_of, m):
                    continue
                derived.append({
                    "source": anc,
                    "type": "broader",
                    "target": m,
                    "rationale": (
                        f"Associative kümeden türetildi; ortak hiyerarşik ata: '{anc}'."
                    ),
                    "confidence": "existing_parent",
                    "cluster": sc_sorted,
                })
            continue

        if not use_llm:
            needs_llm.append({
                "cluster": sc_sorted,
                **({"oksuz_uyeler": targets} if orphans_only else {}),
                "size": len(sc_sorted),
                "density": round(density(graph, sc_sorted), 2),
                "confidence": "needs_llm",
                "internal_relations": internal,
            })
            continue

        prompt = build_prompt(
            targets, internal, evidences,
            ancestor_hint=ancestor_hint,
            known_new_uppers=(sorted(resolver.new_uppers) if resolver else None),
            placed_context=placed_context,
        )
        try:
            raw = call_llm(prompt)
            llm_called += 1
        except Exception as exc:
            llm_errors += 1
            logger.error(f"LLM call failed for cluster {sc_sorted}: {exc}")
            review.append({
                "cluster": sc_sorted,
                "confidence": "llm_error",
                "error": str(exc),
                "internal_relations": internal,
            })
            continue

        parsed = _parse_llm_response(raw)
        if parsed is None:
            llm_errors += 1
            logger.warning(f"LLM JSON parse failed for cluster {sc_sorted}")
            review.append({
                "cluster": sc_sorted,
                "confidence": "llm_error",
                "error": "json_parse_failed",
                "raw_response": raw[:500],
                "internal_relations": internal,
            })
            continue

        theme_count = (parsed.get("theme_count") or "").strip().lower() or "unknown"
        groups = parsed.get("groups", []) or []

        proposals: List[Tuple[str, List[str], str, bool]] = []
        for grp in groups:
            if not isinstance(grp, dict):
                continue
            up_raw = (grp.get("upper_concept") or "").strip()
            if tr_lower(up_raw) in INVALID_UPPER_CONCEPTS:
                if up_raw:
                    invalid_upper_skipped += 1
                    logger.warning(
                        f"Geçersiz üst kavram atlandı ({up_raw!r}); küme: {sc_sorted}"
                    )
                continue
            if up_raw in labels:
                up = up_raw
            elif tr_lower(up_raw) in labels:
                up = tr_lower(up_raw)
            else:
                up = tr_lower(up_raw)
                if resolver is not None:
                    resolved, info = resolver.resolve(up)
                    if info:
                        refine_stats[f"tekillestirme.{info['yontem']}"] += 1
                        logger.info(
                            f"Yeni üst kavram eşlendi ({info['yontem']}): "
                            f"{up!r} -> {resolved!r}"
                        )
                        up = resolved
                        dedupe_map[up] = info
            raw_members = [m for m in (grp.get("members") or []) if isinstance(m, str)]
            grp_members = [m for m in raw_members if m in target_set]
            if orphans_only:
                skipped_placed = sum(1 for m in raw_members if m in scset and m not in target_set)
                if skipped_placed:
                    refine_stats["oksuz.yerlesik_uye_atlandi"] += skipped_placed
            proposals.append((up, grp_members, grp.get("rationale", "") or "", up in labels))

        if theme_count != "single" and USE_MULTI_THEME_RECHECK and proposals:
            candidates = sorted({p[0] for p in proposals})
            initial_upper: Dict[str, List[str]] = defaultdict(list)
            for up, grp_members, _r, _e in proposals:
                for m in grp_members:
                    if m != up:
                        initial_upper[m].append(up)
            assignments: Optional[Dict[str, Tuple[List[str], str]]] = None
            try:
                assignments = run_cluster_recheck(targets, candidates, evidences)
                recheck_stats["called"] += 1
            except Exception as exc:
                logger.error(f"Yeniden değerlendirme çağrısı başarısız ({sc_sorted}): {exc}")
            if assignments is None:
                recheck_stats["errors"] += 1
                logger.warning(
                    f"Yeniden değerlendirme kullanılamadı; ilk tur kuralı uygulanıyor: {sc_sorted}"
                )
            else:
                chosen_pairs: Set[Tuple[str, str]] = set()
                for m in targets:
                    chosen, gerekce = assignments.get(m, ([], ""))
                    if len(chosen) > 1:
                        recheck_stats["multi_parent_members"] += 1
                    if chosen and set(chosen) != set(initial_upper.get(m, [])):
                        recheck_stats["reassigned_members"] += 1
                    for up in chosen:
                        if up == m:
                            continue
                        chosen_pairs.add((up, m))
                        is_ex = up in labels
                        rec_out = {
                            "source": up,
                            "type": "broader",
                            "target": m,
                            "rationale": gerekce,
                            "confidence": "llm_existing_label" if is_ex else "approved_new_concept",
                            "kabul_kurali": RECHECK_ACCEPTANCE_RULE,
                            "ilk_oneri": initial_upper.get(m, []),
                            "cluster": sc_sorted,
                            "theme_count": theme_count,
                        }
                        if up in dedupe_map:
                            rec_out["tekillestirme"] = dedupe_map[up]
                        if ancestor_hint:
                            rec_out["mevcut_ata_ipucu"] = ancestor_hint["label"]
                        derived.append(rec_out)
                        if not is_ex and resolver is not None:
                            resolver.register(up)
                        recheck_stats["accepted_existing" if is_ex else "accepted_new"] += 1
                        logger.info(
                            f"Yeniden değerlendirme KABUL: {up!r} <- {m!r} "
                            f"(ilk öneri: {initial_upper.get(m, []) or '-'})"
                        )
                for up, grp_members, grp_rationale, is_ex in proposals:
                    for m in grp_members:
                        if m == up or (up, m) in chosen_pairs:
                            continue
                        review.append({
                            "source": up,
                            "type": "broader",
                            "target": m,
                            "rationale": grp_rationale,
                            "confidence": "rejected_after_recheck",
                            "ilk_confidence": "llm_existing_label" if is_ex else "rejected_multi_theme",
                            "ikinci_tur_gerekce": assignments.get(m, ([], ""))[1],
                            "cluster": sc_sorted,
                            "theme_count": theme_count,
                        })
                        recheck_stats["rejected_initial"] += 1
                time.sleep(API_CONFIG.get("initial_delay", 1.0))
                continue

        for up, grp_members, grp_rationale, is_existing in proposals:
            if is_existing:
                confidence = "llm_existing_label"
            elif theme_count == "single":
                confidence = "approved_new_concept"
            else:
                confidence = "rejected_multi_theme"

            for m in grp_members:
                if m == up:
                    continue
                record = {
                    "source": up,
                    "type": "broader",
                    "target": m,
                    "rationale": grp_rationale,
                    "confidence": confidence,
                    "cluster": sc_sorted,
                    "theme_count": theme_count,
                }
                if up in dedupe_map:
                    record["tekillestirme"] = dedupe_map[up]
                if ancestor_hint:
                    record["mevcut_ata_ipucu"] = ancestor_hint["label"]
                if confidence == "rejected_multi_theme":
                    review.append(record)
                    logger.info(
                        f"Yeni kavram elendi (theme_count={theme_count!r}): "
                        f"{up!r} <- {m!r}"
                    )
                else:
                    derived.append(record)
                    if confidence == "approved_new_concept" and resolver is not None:
                        resolver.register(up)
                    if confidence == "approved_new_concept":
                        logger.info(
                            f"Yeni üst kavram OTOMATİK kabul (theme_count='single'): "
                            f"{up!r} -> broader of {m!r}"
                        )

        time.sleep(API_CONFIG.get("initial_delay", 1.0))

    second_layer_stats: Counter = Counter()
    if use_llm and cfg.get("second_layer"):
        sl_records, second_layer_stats = run_second_layer(
            derived, parent_of, labels, data.get("upper_concept_labels") or []
        )
        derived.extend(sl_records)

    if not use_llm and needs_llm:
        derived.extend(needs_llm)

    save_json_file(derived, derived_path)
    if review:
        save_json_file(review, review_path)
    else:
        save_json_file([], review_path)

    confidence_counts = Counter(d.get("confidence") for d in derived)
    review_counts = Counter(r.get("confidence") for r in review)
    logger.info(
        f"Türetilen kayıt: {len(derived)} | derived confidence: {dict(confidence_counts)}"
    )
    logger.info(
        f"Review (manuel onay): {len(review)} | review confidence: {dict(review_counts)}"
    )
    logger.info(f"derived -> {derived_path}")
    logger.info(f"review  -> {review_path}")

    save_run_manifest(
        step_name="hiyerarsi_disi_ust_konular",
        input_files=[input_path] + ([evidence_path] if evidences else []),
        output_files=[derived_path, review_path],
        counts={
            "input_relationships": len(rels),
            "evidence_labels_loaded": len(evidences),
            "graph_nodes_with_evidence": nodes_with_evidence,
            "input_labels": len(labels),
            "related_graph_nodes": graph.number_of_nodes(),
            "related_graph_edges": graph.number_of_edges(),
            "subclusters": len(clusters),
            "derived_records": len(derived),
            "review_records": len(review),
            "llm_called": llm_called,
            "llm_errors": llm_errors,
            "invalid_upper_skipped": invalid_upper_skipped,
            **{f"derived.{k}": v for k, v in confidence_counts.items()},
            **{f"review.{k}": v for k, v in review_counts.items()},
            **{f"recheck.{k}": v for k, v in recheck_stats.items()},
            **{f"iyilestirme.{k}": v for k, v in refine_stats.items()},
            **{f"ikinci_katman.{k}": v for k, v in second_layer_stats.items()},
        },
        extra_config={
            "use_llm": use_llm,
            "multi_theme_recheck": bool(use_llm and USE_MULTI_THEME_RECHECK),
            "use_evidence": bool(USE_EVIDENCE and evidences),
            "evidence_max_chars": EVIDENCE_MAX_CHARS,
            "density_split_threshold": DENSITY_SPLIT_THRESHOLD,
            "ancestor_depth": DEFAULT_ANCESTOR_DEPTH,
            "hierarchy_refinement": {
                "shared_ancestor_fix": most_specific,
                "existing_parent_mode": ep_mode,
                "dedupe_new_uppers": bool(resolver is not None),
                "new_upper_dedupe_threshold": cfg.get("new_upper_dedupe_threshold"),
                "second_layer": bool(use_llm and cfg.get("second_layer")),
                "step6_orphans_only": orphans_only,
            },
        },
        script="hiyerarsi_disi_ust_konular.py",
        notes=(
            "related-only grafı yoğunluk-aware alt-kümelere böler. "
            "Mevcut hiyerarşik ortak ata varsa LLM'siz bağlar (existing_parent); "
            "yoksa iki-aşamalı LLM çağrısı yapar (evidence ile). Tek temalı "
            "kümelerde öneriler doğrudan kabul edilir. Çok temalı kümelerde "
            "kümenin TÜM üyeleri, o küme için önerilen TÜM üst kavramlarla ikinci "
            "bir LLM çağrısında yeniden değerlendirilir; her üye IS-A testini "
            "geçen aday(lar)a atanır (kabul_kurali=kume_yeniden_degerlendirme), "
            "seçilmeyen ilk tur önerileri review'a yazılır (rejected_after_recheck). "
            "Çağrı başarısızsa ilk tur kuralı uygulanır. Manuel onay AKIŞI YOKTUR. "
            "Ekim 2026: ortak ata en özel ata olarak seçilir ve (mode=llm) yalnızca "
            "istemde aday olarak verilir; yeni üst kavramlar yazımsal/embedding "
            "eşlemesiyle tekilleştirilir; ebeveynsiz yeni üst kavramlar ikinci katman "
            "geçişiyle mevcut hiyerarşiye bağlanır (confidence=second_layer)."
        ),
    )


if __name__ == "__main__":
    main()
