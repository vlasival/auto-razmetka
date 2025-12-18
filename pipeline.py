#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Universal IE pipeline (Mistral via mistralai SDK) with:
- Standoff entity mentions (char offsets start/end + text)
- Greedy matching evaluation based on mention positions (exact vs partial overlap)
- P and T formulas (from your lecture slide) and final F1 = 2PT/(P+T)
- Universal (no fixed type/predicate lists)

Outputs (to --out):
- prediction.json: objects, mentions(standoff), relations
- annotated_text.md: inline tags using standoff spans + sentence-level relation tags
- ontology_skeleton.json: classes + predicates + inferred domain/range
- evaluation.json (if --gold provided): K1/K2/Miss/Error + P/T/F1 + debug info

Install:
  pip install mistralai

Run:
  export MISTRAL_API_KEY="..."
  python mistral_ie_pipeline_standoff_greedy_v7.py --text-file input.txt --gold gold.json --out out_run

Notes on standoff offsets:
- We ask LLM to return mentions with "surface" only (exact substring),
  then we deterministically assign offsets by scanning the text in order.
  This avoids LLM mistakes in counting characters.

Author: generated for Ivan
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Protocol, runtime_checkable, Set

try:
    from mistralai import Mistral
except Exception:
    Mistral = None  # type: ignore


# -----------------------------
# Logging
# -----------------------------

def log(msg: str) -> None:
    print(f"[pipeline] {msg}")


# -----------------------------
# IO
# -----------------------------

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def write_text(path: str, s: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)

def safe_json_loads(s: str) -> Any:
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        return json.loads(s)
    i = s.find("{")
    j = s.rfind("}")
    if i == -1 or j == -1 or j <= i:
        raise ValueError("No JSON object boundaries found in model output.")
    return json.loads(s[i:j+1])


# -----------------------------
# Normalization / sanitization
# -----------------------------

_TYPE_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_PRED_TOKEN_RE = re.compile(r"^[a-z][A-Za-z0-9_]{0,63}$")
_YEAR_SUFFIX_RE = re.compile(r"\b((?:19|20)\d{2})[-–]?[а-я]+\b", re.IGNORECASE)

def norm_label(s: str) -> str:
    s = (s or "").strip().lower().replace("ё", "е")
    s = _YEAR_SUFFIX_RE.sub(r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s

def sanitize_type(t: str) -> str:
    t = (t or "").strip()
    if not t:
        return "Thing"
    t = re.sub(r"[^A-Za-z0-9_]", "_", t)[:64]
    return t if _TYPE_TOKEN_RE.match(t) else "Thing"

def sanitize_pred(p: str) -> str:
    p = (p or "").strip()
    if not p:
        return "relatedTo"
    p = re.sub(r"[^A-Za-z0-9_]", "_", p)[:64]
    return p if _PRED_TOKEN_RE.match(p) else "relatedTo"


# -----------------------------
# Validation / cleanup
# -----------------------------

def ensure_objects(objects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only objects with a non-empty label; sanitize 'type' token."""
    out: List[Dict[str, Any]] = []
    for o in objects:
        label = (o.get("label") or "").strip()
        if not label:
            continue
        out.append({
            "id": o.get("id", ""),
            "type": sanitize_type(o.get("type", "Thing")),
            "label": label,
        })
    return out

def ensure_relations(relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only relations with subj/pred/obj; sanitize predicate token."""
    out: List[Dict[str, Any]] = []
    for r in relations:
        subj = r.get("subj")
        obj = r.get("obj")
        pred = r.get("pred")
        if not subj or not obj or not pred:
            continue
        out.append({
            "subj": subj,
            "pred": sanitize_pred(pred),
            "obj": obj,
        })
    return out

def dedupe_objects(objects: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Dedupe by (type, norm_label(label)). Assign compact ids E1..En.

    Returns:
      - deduped objects with new ids
      - id_map: old_id -> new_id
    """
    seen: Dict[Tuple[str, str], str] = {}
    best_label: Dict[Tuple[str, str], str] = {}
    id_map: Dict[str, str] = {}
    next_id = 1

    for o in objects:
        key = (o["type"], norm_label(o["label"]))
        if key not in seen:
            seen[key] = f"E{next_id}"
            next_id += 1
            best_label[key] = o["label"]

    for o in objects:
        key = (o["type"], norm_label(o["label"]))
        old = o.get("id", "")
        if old:
            id_map[old] = seen[key]

    keyed = [(int(eid[1:]), eid, key) for key, eid in seen.items()]
    keyed.sort()

    deduped: List[Dict[str, Any]] = []
    for _, eid, key in keyed:
        t, _ = key
        deduped.append({"id": eid, "type": t, "label": best_label[key]})

    return deduped, id_map

def remap_mentions(mentions: List[Dict[str, Any]], id_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Remap mention.object_id from old ids to new ids (after dedupe)."""
    out: List[Dict[str, Any]] = []
    for m in mentions:
        surf = (m.get("surface") or "").strip()
        oid = m.get("object_id")
        if not surf or not oid:
            continue
        out.append({"object_id": id_map.get(oid, oid), "surface": surf})
    return out

def remap_relations(relations: List[Dict[str, Any]], id_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Remap relation subj/obj ids from old ids to new ids (after dedupe)."""
    out: List[Dict[str, Any]] = []
    for r in relations:
        if "subj" not in r or "obj" not in r or "pred" not in r:
            continue
        out.append({
            "subj": id_map.get(r["subj"], r["subj"]),
            "pred": r["pred"],
            "obj": id_map.get(r["obj"], r["obj"]),
        })
    return out


# -----------------------------
# Standoff offsets
# -----------------------------

def assign_standoff_offsets(text: str, mentions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert mentions with surfaces into standoff mentions with start/end.

    Strategy (deterministic, robust vs LLM):
    - Process mentions in order as returned by the model.
    - For each surface, find the next occurrence at/after a running cursor.
      If none found, fall back to the first occurrence anywhere.
    - Each found span is reserved (no overlap with already chosen spans for the SAME surface sequence).
    - Returns mentions with: mention_id, object_id, start, end, text.
    """
    out: List[Dict[str, Any]] = []
    cursor = 0
    used: Set[Tuple[int, int]] = set()
    next_mid = 1

    for m in mentions:
        surf = (m.get("surface") or "").strip()
        oid = m.get("object_id")
        if not surf or not oid:
            continue

        idx = text.find(surf, cursor)
        if idx == -1:
            idx = text.find(surf)
        if idx == -1:
            continue

        start = idx
        end = idx + len(surf)

        # If exact span already used, try to find another occurrence after end
        if (start, end) in used:
            idx2 = text.find(surf, end)
            if idx2 != -1:
                start = idx2
                end = idx2 + len(surf)

        used.add((start, end))
        out.append({
            "mention_id": f"M{next_mid}",
            "object_id": oid,
            "start": start,
            "end": end,
            "text": text[start:end],
        })
        next_mid += 1
        cursor = end

    return out


# -----------------------------
# LLM abstraction
# -----------------------------

@runtime_checkable
class LLMClient(Protocol):
    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 1200) -> str:
        ...

@dataclasses.dataclass
class MistralSDKClient:
    api_key: str
    model: str = "mistral-small-latest"

    def __post_init__(self) -> None:
        if Mistral is None:
            raise RuntimeError("mistralai is not installed. Install: pip install mistralai")
        self._client = Mistral(api_key=self.api_key)

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 1200) -> str:
        resp = self._client.chat.complete(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content


# -----------------------------
# Prompts (universal)
# -----------------------------

def prompt_extract_objects_mentions(text: str) -> List[Dict[str, str]]:
    system = "Ты извлекаешь сущности и их упоминания из текста. Ничего не выдумывай. Верни только JSON."
    user = f"""
Верни ТОЛЬКО валидный JSON без пояснений:
{{
  "objects":[{{"id":"E1","type":"Person","label":"..."}}],
  "mentions":[{{"object_id":"E1","surface":"точный_фрагмент_из_текста"}}]
}}

Правила:
- Не создавай объектов, которых нет в тексте.
- type: универсальный тип (1 токен на английском), PascalCase, только буквы/цифры/_.
  Примеры: Person, Organization, MusicBand, RecordLabel, Album, Song, Place, Event, Year, Award, Studio, Instrument.
- label: каноническое имя объекта (нормализуй падеж/окончания, "1985 году" -> "1985", "Роем ... Бейкером" -> "Рой Томас Бейкер").
- mentions.surface — точный фрагмент из текста (как написано).

Текст:
<<<
{text}
>>>
""".strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]

def prompt_extract_relations(text: str, objects: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    system = "Ты извлекаешь отношения только между данными объектами. Новые объекты создавать нельзя. Верни только JSON."
    user = f"""
Верни ТОЛЬКО валидный JSON без пояснений:
{{"relations":[{{"subj":"E1","pred":"memberOf","obj":"E2"}}]}}

Правила:
- Новые объекты создавать НЕЛЬЗЯ, используй только id из списка objects.
- pred: универсальный предикат (1 токен на английском), camelCase, только буквы/цифры/_.
  Примеры: hasMember, memberOf, locatedIn, occurredInYear, recordedAt, releasedBy, producedBy, composedBy, performedAt.
- Добавляй связь только если она явно следует из текста.

Objects (JSON):
{json.dumps(objects, ensure_ascii=False)}

Текст:
<<<
{text}
>>>
""".strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# -----------------------------
# Ontology skeleton
# -----------------------------

def build_ontology_skeleton(objects: List[Dict[str, Any]], relations: List[Dict[str, Any]]) -> Dict[str, Any]:
    classes = sorted({o["type"] for o in objects})
    props = sorted({r["pred"] for r in relations})
    id2type = {o["id"]: o["type"] for o in objects}

    dom_rng: Dict[str, Dict[str, Set[str]]] = {}
    for r in relations:
        p = r["pred"]
        dom_rng.setdefault(p, {"domain": set(), "range": set()})
        dom_rng[p]["domain"].add(id2type.get(r["subj"], "Thing"))
        dom_rng[p]["range"].add(id2type.get(r["obj"], "Thing"))

    return {
        "classes": classes,
        "objectProperties": props,
        "domainRange": {p: {"domain": sorted(v["domain"]), "range": sorted(v["range"])} for p, v in dom_rng.items()},
    }


# -----------------------------
# Annotated text (standoff -> inline)
# -----------------------------

def annotate_text_standoff(text: str, mentions: List[Dict[str, Any]], objects: List[Dict[str, Any]], relations: List[Dict[str, Any]]) -> str:
    """Produce a human-readable inline annotation using standoff spans.
    Important: we insert from the end to keep offsets valid.
    """
    id2type = {o["id"]: o["type"] for o in objects}

    # Sort by start desc, then longer first
    spans = sorted(
        [m for m in mentions if isinstance(m.get("start"), int) and isinstance(m.get("end"), int)],
        key=lambda m: (m["start"], m["end"]),
        reverse=True,
    )

    out = text
    for m in spans:
        start, end = m["start"], m["end"]
        oid = m["object_id"]
        surf = out[start:end]  # after previous insertions this may shift, but we're going backwards
        t = id2type.get(oid, "Thing")
        tag = f"[[{surf}|{t}|{oid}|{start}:{end}]]"
        out = out[:start] + tag + out[end:]

    # Sentence-level relation tags (heuristic)
    obj2mentions: Dict[str, List[Tuple[int,int]]] = {}
    for m in mentions:
        oid = m.get("object_id")
        if oid is None:
            continue
        if isinstance(m.get("start"), int) and isinstance(m.get("end"), int):
            obj2mentions.setdefault(oid, []).append((m["start"], m["end"]))

    sentences = []
    # keep sentence offsets: split with spans by iterating regex
    for m in re.finditer(r".*?(?:[.!?](?:\s+|$)|$)", text, flags=re.S):
        s0, s1 = m.start(), m.end()
        sent = text[s0:s1]
        if not sent.strip():
            continue
        rel_tags=[]
        for r in relations:
            subj, pred, obj = r.get("subj"), r.get("pred"), r.get("obj")
            if not subj or not pred or not obj:
                continue
            def hit(oid):
                for a,b in obj2mentions.get(oid, []):
                    if a >= s0 and b <= s1:
                        return True
                return False
            if hit(subj) and hit(obj):
                rel_tags.append(f"⟦REL:{pred}({subj}→{obj})@{s0}:{s1}⟧")
        if rel_tags:
            sentences.append(sent.rstrip()+" "+ " ".join(rel_tags))
        else:
            sentences.append(sent.rstrip())

    # Replace original text with per-sentence relation view (no entity tags),
    # and append entity-tagged text below for readability.
    return " ".join(sentences).strip() + "\n\n---\n\n" + out


# -----------------------------
# Greedy matching (gold vs pred) on standoff mentions
# -----------------------------

def span_iou(a0:int,a1:int,b0:int,b1:int) -> float:
    inter = max(0, min(a1,b1) - max(a0,b0))
    if inter == 0:
        return 0.0
    union = (a1-a0) + (b1-b0) - inter
    return inter / union if union else 0.0

def greedy_match_mentions(
    gold_mentions: List[Dict[str, Any]],
    pred_mentions: List[Dict[str, Any]],
    gold_objects: List[Dict[str, Any]],
    pred_objects: List[Dict[str, Any]],
    require_type_match: bool = True,
    partial_iou_threshold: float = 0.0
) -> Dict[str, Any]:
    """Greedy bipartite matching on mentions using IoU score.

    A candidate pair is considered if:
      - spans overlap (IoU > 0)
      - and (optional) entity types match

    Exact match (K1): start/end equal (+ type if require_type_match)
    Partial match (K2): IoU > threshold but not exact.

    Unmatched gold => Miss
    Unmatched pred => Error
    """
    g_id2type = {o["id"]: o["type"] for o in gold_objects}
    p_id2type = {o["id"]: o["type"] for o in pred_objects}

    # Filter only mentions with coords
    g = [m for m in gold_mentions if isinstance(m.get("start"), int) and isinstance(m.get("end"), int)]
    p = [m for m in pred_mentions if isinstance(m.get("start"), int) and isinstance(m.get("end"), int)]

    candidates = []
    for gi, gm in enumerate(g):
        for pj, pm in enumerate(p):
            iou = span_iou(gm["start"], gm["end"], pm["start"], pm["end"])
            if iou <= 0.0:
                continue
            if iou < partial_iou_threshold:
                continue
            if require_type_match:
                gt = g_id2type.get(gm["object_id"], "Thing")
                pt = p_id2type.get(pm["object_id"], "Thing")
                if gt != pt:
                    continue
            candidates.append((iou, gi, pj))

    # sort best first
    candidates.sort(reverse=True, key=lambda x: x[0])

    matched_g = set()
    matched_p = set()
    pairs = []

    for iou, gi, pj in candidates:
        if gi in matched_g or pj in matched_p:
            continue
        matched_g.add(gi)
        matched_p.add(pj)
        pairs.append({"gold": g[gi], "pred": p[pj], "iou": iou})

    # K1 / K2
    K1 = 0
    K2 = 0
    exact_pairs=[]
    partial_pairs=[]
    for pair in pairs:
        gm, pm = pair["gold"], pair["pred"]
        exact = (gm["start"] == pm["start"] and gm["end"] == pm["end"])
        if exact:
            K1 += 1
            exact_pairs.append(pair)
        else:
            K2 += 1
            partial_pairs.append(pair)

    Miss = len(g) - len(matched_g)
    Error = len(p) - len(matched_p)

    return {
        "pairs": pairs,
        "exact_pairs": exact_pairs,
        "partial_pairs": partial_pairs,
        "K1": K1,
        "K2": K2,
        "Miss": Miss,
        "Error": Error,
        "gold_mentions_n": len(g),
        "pred_mentions_n": len(p),
        "unmatched_gold_mentions": [g[i] for i in range(len(g)) if i not in matched_g],
        "unmatched_pred_mentions": [p[i] for i in range(len(p)) if i not in matched_p],
    }


# -----------------------------
# P/T formulas + F1 (slide-based)
# -----------------------------



# -----------------------------
# Relation evaluation (gold vs pred) with entity mapping
# -----------------------------

def dedupe_relations(relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate relation triples (subj,pred,obj) while preserving order."""
    seen = set()
    out: List[Dict[str, Any]] = []
    for r in relations:
        key = (r.get("subj"), r.get("pred"), r.get("obj"))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out

def build_entity_map_from_matches(match_info: Dict[str, Any]) -> Dict[str, str]:
    """Build a mapping pred_object_id -> gold_object_id from mention matches.

    Because object IDs are re-assigned during deduplication, gold and prediction can use
    different IDs for the same real-world entity. We therefore derive an alignment using
    matched mentions (exact+partial). If a predicted entity maps to multiple gold entities,
    we pick the most frequent gold id (tie-broken by larger IoU sum).
    """
    counts: Dict[str, Dict[str, int]] = {}
    iou_sums: Dict[str, Dict[str, float]] = {}

    for pair in (match_info.get("exact_pairs", []) + match_info.get("partial_pairs", [])):
        g = pair.get("gold", {})
        p = pair.get("pred", {})
        g_id = g.get("object_id")
        p_id = p.get("object_id")
        if not g_id or not p_id:
            continue
        counts.setdefault(p_id, {})
        iou_sums.setdefault(p_id, {})
        counts[p_id][g_id] = counts[p_id].get(g_id, 0) + 1
        iou_sums[p_id][g_id] = iou_sums[p_id].get(g_id, 0.0) + float(pair.get("iou", 0.0))

    mapping: Dict[str, str] = {}
    for p_id, g_counts in counts.items():
        # choose gold with max count, then max IoU sum
        best_g = None
        best_cnt = -1
        best_iou = -1.0
        for g_id, cnt in g_counts.items():
            iou = iou_sums.get(p_id, {}).get(g_id, 0.0)
            if cnt > best_cnt or (cnt == best_cnt and iou > best_iou):
                best_g = g_id
                best_cnt = cnt
                best_iou = iou
        if best_g:
            mapping[p_id] = best_g

    return mapping

def _rel_score(g: Tuple[str,str,str], p: Tuple[str,str,str]) -> int:
    """Relation similarity score for greedy matching.

    Score 2: exact (subj,pred,obj all equal)
    Score 1: partial (pred equal AND exactly one endpoint equal)
    Score 0: otherwise
    """
    gs, gp, go = g
    ps, pp, po = p
    if gp != pp:
        return 0
    if gs == ps and go == po:
        return 2
    if (gs == ps) ^ (go == po):  # exactly one endpoint matches
        return 1
    return 0

def greedy_match_relations(
    gold_relations: List[Dict[str, Any]],
    pred_relations: List[Dict[str, Any]],
    pred_to_gold_entity: Dict[str, str],
    allow_partial: bool = True,
) -> Dict[str, Any]:
    """Greedy matching for relation triples with optional partial credit.

    We first map predicted relation endpoints through pred_to_gold_entity so that we can
    compare against gold relations (which are expressed in gold entity IDs).

    We consider a predicted relation 'mappable' only if BOTH endpoints can be mapped.
    Unmappable predicted relations cannot match any gold relation and therefore
    contribute to Error (false positives).

    Matching:
      - Candidate pairs are (gold_i, pred_j) where predicate matches and score>0.
      - Greedy selection by descending score (exact preferred over partial).
      - K1 = number of exact matched pairs (score=2)
      - K2 = number of partial matched pairs (score=1) if allow_partial else 0
      - Miss = gold_total - matched_gold
      - Error = pred_total - matched_pred
    """
    gold_clean = ensure_relations(gold_relations)
    pred_clean = ensure_relations(pred_relations)

    gold_clean = dedupe_relations(gold_clean)
    pred_clean = dedupe_relations(pred_clean)

    # Canonical gold tuples
    g_tuples: List[Tuple[str,str,str]] = []
    for r in gold_clean:
        g_tuples.append((r["subj"], sanitize_pred(r["pred"]), r["obj"]))

    # Map prediction endpoints into gold-id space
    p_tuples: List[Tuple[str,str,str]] = []
    p_meta: List[Dict[str, Any]] = []
    for r in pred_clean:
        ps = pred_to_gold_entity.get(r["subj"])
        po = pred_to_gold_entity.get(r["obj"])
        pp = sanitize_pred(r["pred"])
        if ps and po:
            p_tuples.append((ps, pp, po))
            p_meta.append({"orig": r, "mapped": (ps, pp, po), "mappable": True})
        else:
            # keep for debug + error accounting
            p_meta.append({"orig": r, "mapped": None, "mappable": False})

    # Build candidates among mappable preds only
    candidates: List[Tuple[int,int,int]] = []  # (score, gi, pj)
    for gi, g in enumerate(g_tuples):
        for pj, pm in enumerate(p_meta):
            if not pm.get("mappable"):
                continue
            pt = pm["mapped"]  # type: ignore[index]
            s = _rel_score(g, pt)  # 0/1/2
            if s == 0:
                continue
            if s == 1 and not allow_partial:
                continue
            candidates.append((s, gi, pj))

    # Prefer exact over partial; stable tie-break by indices
    candidates.sort(key=lambda x: (x[0], -x[1], -x[2]), reverse=True)

    matched_g = set()
    matched_p = set()
    pairs: List[Dict[str, Any]] = []
    for s, gi, pj in candidates:
        if gi in matched_g or pj in matched_p:
            continue
        matched_g.add(gi)
        matched_p.add(pj)
        pairs.append({
            "gold": gold_clean[gi],
            "pred": p_meta[pj]["orig"],
            "score": s,
            "pred_mapped": p_meta[pj]["mapped"],
        })

    K1 = sum(1 for p in pairs if int(p.get("score",0)) == 2)
    K2 = sum(1 for p in pairs if int(p.get("score",0)) == 1)
    Miss = len(g_tuples) - len(matched_g)
    Error = len(pred_clean) - len(matched_p)

    exact_pairs = [p for p in pairs if int(p.get("score",0)) == 2]
    partial_pairs = [p for p in pairs if int(p.get("score",0)) == 1]

    unmatched_gold = [gold_clean[i] for i in range(len(g_tuples)) if i not in matched_g]

    # unmatched predicted includes both mappable-but-unmatched and unmappable
    unmatched_pred: List[Dict[str, Any]] = []
    # build a set of matched originals for quick check
    matched_orig_ids = set(id(p_meta[pj]["orig"]) for pj in matched_p)
    for pm in p_meta:
        if id(pm["orig"]) in matched_orig_ids:
            continue
        unmatched_pred.append(pm)

    return {
        "pairs": pairs,
        "exact_pairs": exact_pairs,
        "partial_pairs": partial_pairs,
        "K1": K1,
        "K2": K2,
        "Miss": Miss,
        "Error": Error,
        "gold_relations_n": len(g_tuples),
        "pred_relations_n": len(pred_clean),
        "unmatched_gold_relations": unmatched_gold,
        "unmatched_pred_relations": unmatched_pred,
        "mappable_pred_relations_n": sum(1 for pm in p_meta if pm.get("mappable")),
        "unmappable_pred_relations_n": sum(1 for pm in p_meta if not pm.get("mappable")),
    }

def compute_P_T_F1_counts(
    K1: int, K2: int, Miss: int, Error: int,
    beta: float, gamma: float,
) -> Dict[str, Any]:
    """Compute P, T, F1 from counts using the same slide-style structure.

    For relations, non-key attributes are not used, so the beta-weighted sums are 0.
    Recommended usage for relations: beta=0.0.
    """
    beta = max(0.0, min(1.0, float(beta)))
    gamma = max(0.0, min(0.999999, float(gamma)))

    denom_P = (1.0 + beta) * (K1 + Miss + K2) if (K1 + Miss + K2) else 1.0
    denom_T = (1.0 + beta) * (K1 + Error + K2) if (K1 + Error + K2) else 1.0

    # with sums=0, only K1 and (optionally) K2 contribute
    P = (K1 + gamma * K2) / denom_P
    T = (K1 + gamma * K2) / denom_T
    F1 = (2 * P * T / (P + T)) if (P + T) else 0.0

    return {
        "beta": beta,
        "gamma": gamma,
        "K1": int(K1),
        "K2": int(K2),
        "Miss": int(Miss),
        "Error": int(Error),
        "P": P,
        "T": T,
        "F1": F1,
    }

def non_key_attrs_from_object(obj: Dict[str, Any]) -> Dict[str, str]:
    """Define 'non-key' attributes for the slide formulas.

    Keys (NOT counted as non-key here): span positions, type (used for identification)
    Non-key attributes (counted via beta): currently only 'label' (canonical name).

    You can extend this with additional extracted attributes later.
    """
    return {"label": norm_label(obj.get("label", ""))}

def compute_P_T_F1_slide(
    match_info: Dict[str, Any],
    gold_objects: List[Dict[str, Any]],
    pred_objects: List[Dict[str, Any]],
    beta: float,
    gamma: float,
) -> Dict[str, Any]:
    """Compute P, T and final F1.

    We compute attribute agreement for matched mentions via their object_id labels.
    - For each exact pair i (K1): k_i / n_i and k_i / m_i
    - For each partial pair j (K2): k_j / n_j and k_j / m_j

    Where:
      - k is number of correctly predicted non-key attrs (here: label match -> 1 or 0)
      - n is number of non-key attrs in gold (here: 1 if label non-empty)
      - m is number of non-key attrs in system prediction (here: 1 if label non-empty)
    """
    beta = max(0.0, min(1.0, float(beta)))
    gamma = max(0.0, min(0.999999, float(gamma)))

    g_map = {o["id"]: o for o in gold_objects}
    p_map = {o["id"]: o for o in pred_objects}

    def frac_k_over_n(pair) -> float:
        go = g_map.get(pair["gold"]["object_id"], {})
        po = p_map.get(pair["pred"]["object_id"], {})
        g_attrs = non_key_attrs_from_object(go)
        p_attrs = non_key_attrs_from_object(po)
        # n: expert
        n = sum(1 for v in g_attrs.values() if v)
        if n == 0:
            return 0.0
        k = sum(1 for k,v in g_attrs.items() if v and p_attrs.get(k,"") == v)
        return k / n

    def frac_k_over_m(pair) -> float:
        go = g_map.get(pair["gold"]["object_id"], {})
        po = p_map.get(pair["pred"]["object_id"], {})
        g_attrs = non_key_attrs_from_object(go)
        p_attrs = non_key_attrs_from_object(po)
        m = sum(1 for v in p_attrs.values() if v)
        if m == 0:
            return 0.0
        k = sum(1 for k,v in g_attrs.items() if v and p_attrs.get(k,"") == v)
        return k / m

    K1 = int(match_info["K1"])
    K2 = int(match_info["K2"])
    Miss = int(match_info["Miss"])
    Error = int(match_info["Error"])

    exact_pairs = match_info["exact_pairs"]
    partial_pairs = match_info["partial_pairs"]

    sum_kn_exact = sum(frac_k_over_n(p) for p in exact_pairs)
    sum_kn_partial = sum(frac_k_over_n(p) for p in partial_pairs)

    sum_km_exact = sum(frac_k_over_m(p) for p in exact_pairs)
    sum_km_partial = sum(frac_k_over_m(p) for p in partial_pairs)

    # Slide formulas
    denom_P = (1.0 + beta) * (K1 + Miss + K2) if (K1 + Miss + K2) else 1.0
    denom_T = (1.0 + beta) * (K1 + Error + K2) if (K1 + Error + K2) else 1.0

    P = (K1 + beta * sum_kn_exact + gamma * (K2 + beta * sum_kn_partial)) / denom_P
    T = (K1 + beta * sum_km_exact + gamma * (K2 + beta * sum_km_partial)) / denom_T

    F1 = (2 * P * T / (P + T)) if (P + T) else 0.0

    return {
        "beta": beta,
        "gamma": gamma,
        "K1": K1,
        "K2": K2,
        "Miss": Miss,
        "Error": Error,
        "P": P,
        "T": T,
        "F1": F1,
    }


# -----------------------------
# Pipeline
# -----------------------------

def run_pipeline(text: str, llm: LLMClient) -> Dict[str, Any]:
    log("Stage 1/6: LLM extract objects+mentions (surface)")
    raw1 = llm.chat(prompt_extract_objects_mentions(text), temperature=0.2, max_tokens=1800)
    data1 = safe_json_loads(raw1)

    objects_raw = data1.get("objects", [])
    mentions_raw = data1.get("mentions", [])
    log(f"LLM returned: objects={len(objects_raw)} mentions={len(mentions_raw)}")

    log("Stage 2/6: validate + dedupe ids")
    objects = ensure_objects(objects_raw)
    mentions = mentions_raw
    objects, id_map = dedupe_objects(objects)
    mentions = remap_mentions(mentions, id_map)
    log(f"After cleanup: objects={len(objects)} mentions={len(mentions)}")

    log("Stage 3/6: assign standoff offsets")
    mentions_standoff = assign_standoff_offsets(text, mentions)
    log(f"Standoff mentions: {len(mentions_standoff)}")

    log("Stage 4/6: LLM extract relations")
    raw2 = llm.chat(prompt_extract_relations(text, objects), temperature=0.1, max_tokens=1600)
    data2 = safe_json_loads(raw2)
    relations_raw = data2.get("relations", [])
    log(f"LLM returned: relations={len(relations_raw)}")

    relations = ensure_relations(relations_raw)
    relations = remap_relations(relations, id_map)
    log(f"After filtering/remap: relations={len(relations)}")

    log("Stage 5/6: build ontology skeleton")
    ontology = build_ontology_skeleton(objects, relations)

    log("Stage 6/6: build annotated text")
    annotated = annotate_text_standoff(text, mentions_standoff, objects, relations)

    return {
        "text": text,
        "objects": objects,
        "mentions": mentions_standoff,
        "relations": relations,
        "annotated_text": annotated,
        "ontology_skeleton": ontology,
        "raw_llm": {"objects_mentions": raw1, "relations": raw2},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=str, default=None)
    ap.add_argument("--text-file", type=str, default=None)
    ap.add_argument("--gold", type=str, default=None, help="Gold JSON (standoff mentions) for evaluation")
    ap.add_argument("--out", type=str, default="out")
    ap.add_argument("--model", type=str, default="mistral-small-latest")
    ap.add_argument("--beta", type=float, default=0.5, help="beta (<=1): weight of non-key attributes")
    ap.add_argument("--gamma", type=float, default=0.5, help="gamma (<1): weight of partially identified objects")
    ap.add_argument("--partial-iou", type=float, default=0.1, help="IoU threshold for counting partial matches (K2)")
    ap.add_argument("--no-type-match", action="store_true", help="Allow matching mentions of different types (NOT recommended)")
    args = ap.parse_args()

    if args.text_file:
        text = read_text(args.text_file)
    elif args.text:
        text = args.text
    else:
        print("Provide --text or --text-file", file=sys.stderr)
        sys.exit(2)

    gold_data = None
    if args.gold:
        with open(args.gold, "r", encoding="utf-8") as f:
            gold_data = json.load(f)

    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not api_key:
        print("Set MISTRAL_API_KEY env var.", file=sys.stderr)
        sys.exit(2)

    log(f"Using model={args.model}")
    llm: LLMClient = MistralSDKClient(api_key=api_key, model=args.model)

    result = run_pipeline(text, llm)

    os.makedirs(args.out, exist_ok=True)
    write_json(os.path.join(args.out, "prediction.json"), {
        "text": result["text"],
        "objects": result["objects"],
        "mentions": result["mentions"],
        "relations": result["relations"],
    })
    write_text(os.path.join(args.out, "annotated_text.md"), result["annotated_text"])
    write_json(os.path.join(args.out, "ontology_skeleton.json"), result["ontology_skeleton"])

    if gold_data is not None:
        log("Evaluation: greedy matching on standoff mentions + slide P/T/F1")
        # --- Mention evaluation (entity mentions with standoff spans)
        match_mentions = greedy_match_mentions(
            gold_mentions=gold_data.get("mentions", []),
            pred_mentions=result.get("mentions", []),
            gold_objects=gold_data.get("objects", []),
            pred_objects=result.get("objects", []),
            require_type_match=not args.no_type_match,
            partial_iou_threshold=args.partial_iou,
        )
        metrics_mentions = compute_P_T_F1_slide(
            match_info=match_mentions,
            gold_objects=gold_data.get("objects", []),
            pred_objects=result.get("objects", []),
            beta=args.beta,
            gamma=args.gamma,
        )

        # Build entity alignment pred_entity_id -> gold_entity_id using matched mentions
        pred_to_gold_entity = build_entity_map_from_matches(match_mentions)

        # --- Relation evaluation (triples), compared in gold-ID space via the mapping above
        match_relations = greedy_match_relations(
            gold_relations=gold_data.get("relations", []),
            pred_relations=result.get("relations", []),
            pred_to_gold_entity=pred_to_gold_entity,
            allow_partial=True,
        )
        # Relations P/T/F1 (micro-averaged counts)
        metrics_relations = compute_P_T_F1_counts(
            K1=match_relations["K1"],
            K2=match_relations["K2"],
            Miss=match_relations["Miss"],
            Error=match_relations["Error"],
            beta=args.beta,
            gamma=args.gamma,
        )

        # --- Overall (mentions + relations) as micro-averaged counts (beta=0 to avoid
        # penalizing relations by attribute-scaling that doesn't apply to them)
        overall_counts = {
            "K1": int(match_mentions["K1"]) + int(match_relations["K1"]),
            "K2": int(match_mentions["K2"]) + int(match_relations["K2"]),
            "Miss": int(match_mentions["Miss"]) + int(match_relations["Miss"]),
            "Error": int(match_mentions["Error"]) + int(match_relations["Error"]),
        }
        metrics_overall = compute_P_T_F1_counts(
            K1=overall_counts["K1"],
            K2=overall_counts["K2"],
            Miss=overall_counts["Miss"],
            Error=overall_counts["Error"],
            beta=args.beta,
            gamma=args.gamma,
        )

        evaluation = {
            "mentions": {
                "matching": {
                    "K1": match_mentions["K1"],
                    "K2": match_mentions["K2"],
                    "Miss": match_mentions["Miss"],
                    "Error": match_mentions["Error"],
                    "gold_mentions_n": match_mentions["gold_mentions_n"],
                    "pred_mentions_n": match_mentions["pred_mentions_n"],
                },
                "P_T_F1": metrics_mentions,
                "debug": {
                    "exact_pairs": match_mentions["exact_pairs"],
                    "partial_pairs": match_mentions["partial_pairs"],
                    "unmatched_gold_mentions": match_mentions["unmatched_gold_mentions"],
                    "unmatched_pred_mentions": match_mentions["unmatched_pred_mentions"],
                },
            },
            "relations": {
                "matching": {
                    "K1": match_relations["K1"],
                    "K2": match_relations["K2"],
                    "Miss": match_relations["Miss"],
                    "Error": match_relations["Error"],
                    "gold_relations_n": match_relations["gold_relations_n"],
                    "pred_relations_n": match_relations["pred_relations_n"],
                    "mappable_pred_relations_n": match_relations["mappable_pred_relations_n"],
                    "unmappable_pred_relations_n": match_relations["unmappable_pred_relations_n"],
                },
                "P_T_F1": metrics_relations,
                "entity_mapping": {
                    "pred_entities_mapped_n": len(pred_to_gold_entity),
                    "pred_to_gold_entity": pred_to_gold_entity,
                },
                "debug": {
                    "exact_pairs": match_relations["exact_pairs"],
                    "partial_pairs": match_relations["partial_pairs"],
                    "unmatched_gold_relations": match_relations["unmatched_gold_relations"],
                    "unmatched_pred_relations": match_relations["unmatched_pred_relations"],
                },
            },
            "overall": {
                "matching": overall_counts,
                "P_T_F1": metrics_overall,
            },
        }

        write_json(os.path.join(args.out, "evaluation.json"), evaluation)

        log("=== Evaluation (mentions) ===")
        log(f"K1={match_mentions['K1']} K2={match_mentions['K2']} Miss={match_mentions['Miss']} Error={match_mentions['Error']}")
        log(f"P={metrics_mentions['P']:.4f} T={metrics_mentions['T']:.4f} F1={metrics_mentions['F1']:.4f} (beta={metrics_mentions['beta']}, gamma={metrics_mentions['gamma']})")

        log("=== Evaluation (relations) ===")
        log(f"K1={match_relations['K1']} K2={match_relations['K2']} Miss={match_relations['Miss']} Error={match_relations['Error']}")
        log(f"P={metrics_relations['P']:.4f} T={metrics_relations['T']:.4f} F1={metrics_relations['F1']:.4f} (beta={metrics_relations['beta']}, gamma={metrics_relations['gamma']})")

        log("=== Evaluation (overall) ===")
        log(f"K1={overall_counts['K1']} K2={overall_counts['K2']} Miss={overall_counts['Miss']} Error={overall_counts['Error']}")
        log(f"P={metrics_overall['P']:.4f} T={metrics_overall['T']:.4f} F1={metrics_overall['F1']:.4f} (beta={metrics_overall['beta']}, gamma={metrics_overall['gamma']})")
    else:
        log("Gold not provided; skipping evaluation.")

    log(f"Saved to: {args.out}")


if __name__ == "__main__":
    main()
