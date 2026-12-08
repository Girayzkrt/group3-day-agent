"""BLANC for the coreference chains of a collected day against the GOLD day (C6).

BLANC (Recasens & Hovy 2011) scores coreference on links between pairs of mentions: coreference links (both mentions
in one entity) and non-coreference links (in different entities). F of each kind, averaged. We use the version of
Luo et al. (2014) for system mentions that differ from the GOLD mentions: links are counted in each day over its own
mentions, and a link is correct if the same link is in the other day.

Our mentions live in events, so a system mention is "the same mention" as a GOLD mention when:
- its event is aligned to the GOLD event by the course scorer (event_alignment of its results), and
- it is in the same role (with_whom by default), and
- its text matches the GOLD text (scorer's jaccard >= MENTION_THRESHOLD), one-to-one per event and role.
A system mention without such a GOLD mention keeps its own id: its links can only be wrong.

By default only with_whom counts. `who` is the narrator in every event, so its many links (190 for a day of 20
events) are trivially right and would hide the with_whom mistakes; pass roles=("who", "with_whom") to include it.
"""

import re
from itertools import combinations

MENTION_THRESHOLD = 0.5  # the scorer's ENTITY_THRESHOLDS["jaccard"]
DEFAULT_ROLES = ("with_whom",)
PLACEHOLDER = re.compile(r"^\s*<[^>]*>\s*$")


def normalize(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip(" .,;:!?")


def day_mentions(day: dict, roles) -> list:
    """(event key, role, text) for each value of the roles in the events and for each chain mention of these roles
    (e.g. photo.gold.with_whom of the example days), without duplicates."""
    mentions, seen = [], set()

    def add(event, role, text):
        key = (event, role, normalize(text))
        if text and not PLACEHOLDER.match(str(text)) and key not in seen:
            seen.add(key)
            mentions.append((event, role, str(text)))

    for key, event in day.items():
        if key.startswith("event") and isinstance(event, dict):
            for role in roles:
                values = event.get(role) or []
                for value in values if isinstance(values, list) else [values]:
                    add(key, role, value)
    for chain in day.get("coreference_chains", []):
        for mention in chain.get("mentions", []):
            role = mention.get("field", "").split(".")[-1]
            if role in roles:
                add(mention.get("event"), role, mention.get("mention", ""))
    return mentions


def entity_of(day: dict) -> dict:
    """(event, role, normalized text) -> entity id, from the chains."""
    entities = {}
    for chain in day.get("coreference_chains", []):
        for mention in chain.get("mentions", []):
            role = mention.get("field", "").split(".")[-1]
            entities[(mention.get("event"), role, normalize(mention.get("mention", "")))] = chain.get("entity_id")
    return entities


def links(mention_ids: list, entity: dict) -> tuple:
    """(coreference links, non-coreference links) as sets of sorted id pairs."""
    coref, non_coref = set(), set()
    for a, b in combinations(mention_ids, 2):
        pair = tuple(sorted((a, b), key=str))
        (coref if entity[a] == entity[b] else non_coref).add(pair)
    return coref, non_coref


def prf(key: set, response: set):
    """Precision, recall, F of the response links; None when neither has links of this kind."""
    if not key and not response:
        return None
    hits = len(key & response)
    precision = hits / len(response) if response else 0.0
    recall = hits / len(key) if key else 0.0
    f = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f}


def map_mentions(gold_day, system_day, alignment, match, roles, threshold=MENTION_THRESHOLD) -> dict:
    """system mention -> GOLD mention, for the mentions of aligned events (one-to-one, best total match)."""
    gold_by = {}
    for mention in day_mentions(gold_day, roles):
        gold_by.setdefault((mention[0], mention[1]), []).append(mention)
    system_by = {}
    for mention in day_mentions(system_day, roles):
        system_by.setdefault((mention[0], mention[1]), []).append(mention)
    mapping = {}
    for gold_key, system_key in alignment:
        for role in roles:
            gold_list = gold_by.get((gold_key, role), [])
            system_list = system_by.get((system_key, role), [])
            pairs = sorted(((match(g[2], s[2]), i, j) for i, g in enumerate(gold_list)
                            for j, s in enumerate(system_list)), reverse=True)
            used_gold, used_system = set(), set()
            for score, i, j in pairs:  # greedy on the best match; mention lists are short
                if score < threshold or i in used_gold or j in used_system:
                    continue
                used_gold.add(i)
                used_system.add(j)
                mapping[system_list[j]] = gold_list[i]
    return mapping


def blanc(gold_day: dict, system_day: dict, alignment, match, roles=DEFAULT_ROLES) -> dict:
    """BLANC of the system chains. alignment: (gold event key, system event key) pairs, e.g. from the scorer's
    event_alignment; match(gold_text, system_text) -> 0..1, e.g. the scorer's jaccard_match.
    Returns {"blanc", "coref": {p, r, f1}, "non_coref": {...}, "gold_mentions", "system_mentions", "mapped"};
    blanc is None when there are fewer than two mentions on both sides."""
    alignment = [(pair["gold"], pair["system"]) if isinstance(pair, dict) else tuple(pair[:2]) for pair in alignment]
    gold_mentions, system_mentions = day_mentions(gold_day, roles), day_mentions(system_day, roles)
    mapping = map_mentions(gold_day, system_day, alignment, match, roles)
    gold_entities, system_entities = entity_of(gold_day), entity_of(system_day)

    def gold_id(mention):
        return ("gold",) + mention[:2] + (normalize(mention[2]),)

    key_entity = {}
    for mention in gold_mentions:
        key_entity[gold_id(mention)] = gold_entities.get((mention[0], mention[1], normalize(mention[2])),
                                                         ("singleton",) + gold_id(mention))
    response_entity = {}
    for mention in system_mentions:
        mention_id = gold_id(mapping[mention]) if mention in mapping else ("system",) + mention[:2] + (
            normalize(mention[2]),)
        response_entity[mention_id] = system_entities.get((mention[0], mention[1], normalize(mention[2])),
                                                          ("singleton",) + mention_id)

    key_coref, key_non = links(list(key_entity), key_entity)
    response_coref, response_non = links(list(response_entity), response_entity)
    coref, non_coref = prf(key_coref, response_coref), prf(key_non, response_non)
    parts = [part["f1"] for part in (coref, non_coref) if part is not None]
    return {"blanc": sum(parts) / len(parts) if parts else None, "coref": coref, "non_coref": non_coref,
            "gold_mentions": len(key_entity), "system_mentions": len(response_entity), "mapped": len(mapping)}
