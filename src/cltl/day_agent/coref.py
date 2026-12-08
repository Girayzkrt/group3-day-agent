"""Coreference chains for a collected day (C2): who / with_whom mentions -> entities, with aliases merged.

The course scorer matches who and with_whom through the coreference chains: "his wife Gerda" in one event and "Gerda"
in another score as the same person only if both mentions are in one chain whose entity is aligned with the GOLD
entity. Without chains they are compared as plain labels. The two example agents write chains (with the LLM); this
module writes them without an LLM, so the output is the same every run.

How mentions become entities:
1. Every value of who and with_whom in every event is a mention: (event key, field, text).
2. A mention gets a key. With a proper name ("flatmate Lotte", "Dr. Bakker, the lab supervisor", "his colleague Tom")
   the key is the name without titles: {"lotte"}, {"bakker"}, {"tom"}. Without one ("her mother", "about 150 fellow
   students") the key is the content words: {"mother"}, {"fellow", "students"}.
3. Mentions with the same key are one entity. Aliases are merged: a key that is part of exactly one other key joins
   it ("Tom" -> "Tom Smith", "students" -> "fellow students"). A key that fits two others ("Tom" with "Tom Smith"
   and "Tom Jones") stays on its own, since we cannot tell which one is meant.
4. The narrator (all `who` mentions and any mention of the narrator's name) is one entity.

Pure Python, no LLM, no I/O. The output has the shape of the example days:
    {"entity_id": "lotte", "name": "Lotte", "type": "person", "description": "flatmate",
     "mentions": [{"event": "event3", "field": "with_whom", "mention": "flatmate Lotte"}, ...]}
"""

import re
from collections import OrderedDict

# ---------------------------------------------------------------------------------------------------------------------
# Word lists (tune these)
# ---------------------------------------------------------------------------------------------------------------------

COREFERENCE_ROLES = ["who", "with_whom"]
# Words that do not identify a person: determiners, possessives, quantifiers ("about 150 fellow students")
FUNCTION_WORDS = {"a", "an", "the", "my", "his", "her", "their", "our", "your", "its", "some", "about", "around",
                  "roughly", "approximately", "few", "several", "many", "other", "others", "of", "and", "with", "from",
                  "at", "in", "on", "to", "for", "by", "who", "is", "was", "all", "both", "two", "three", "four", "five",
                  "six", "seven", "eight", "nine", "ten", "dozen", "couple"}
# Titles in front of a name: "Dr. Bakker" and "Bakker" are the same person
TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof", "professor", "sir", "aunt", "uncle", "grandma", "grandpa", "auntie"}
# Relation words: kept as the description of the entity ("flatmate Lotte" -> description "flatmate")
RELATION_WORDS = {"friend", "friends", "flatmate", "roommate", "housemate", "colleague", "colleagues", "coworker",
                  "boss", "manager", "supervisor", "mother", "father", "mom", "mum", "dad", "brother", "sister",
                  "son", "daughter", "wife", "husband", "partner", "girlfriend", "boyfriend", "neighbour", "neighbor",
                  "teacher", "lecturer", "student", "students", "classmate", "classmates", "teammate", "teammates",
                  "grandmother", "grandfather", "grandson", "granddaughter", "cousin", "aunt", "uncle", "nephew",
                  "niece", "patient", "patients", "client", "clients", "customer", "customers", "doctor", "nurse",
                  "instructor", "coach", "trainer", "dog", "cat", "assistant", "parents"}
# A mention without a proper name is a group if it has a number or one of these words, or a plural head noun
GROUP_WORDS = {"friends", "family", "people", "colleagues", "students", "classmates", "team", "group", "parents",
               "participants", "patients", "customers", "clients", "kids", "children", "everyone", "teammates",
               "guests", "crowd", "class", "others", "neighbours", "neighbors", "relatives", "staff"}
ANIMAL_WORDS = {"dog", "cat", "puppy", "kitten", "horse", "pet", "dogs", "cats", "bird", "rabbit"}
# "mother" and "mum" are the same person for a narrator
SYNONYMS = {"mum": "mother", "mom": "mother", "mommy": "mother", "dad": "father", "daddy": "father",
            "roommate": "flatmate", "housemate": "flatmate", "neighbor": "neighbour", "neighbors": "neighbours",
            "coworker": "colleague", "coworkers": "colleagues"}

NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "dozen", "couple", "several", "many",
                "few"}
# Lowercase parts of a surname: "Mrs. de Boer", "Lisa van der Berg"
NAME_PARTICLES = {"de", "van", "der", "den", "ter", "te", "von", "di", "da", "du", "le", "la", "el", "al"}
# Values that are not a mention, e.g. "<PHOTO>" placeholders in the example days
PLACEHOLDER = re.compile(r"^\s*<[^>]*>\s*$")
NAME_TOKEN = re.compile(r"^[A-Z][\w'.-]*$")


# ---------------------------------------------------------------------------------------------------------------------
# One mention -> its key
# ---------------------------------------------------------------------------------------------------------------------

def tokens(text: str) -> list:
    return re.findall(r"[A-Za-z][\w'.-]*|\d+", str(text))


def strip_possessive(word: str) -> str:
    return re.sub(r"'s$|'$", "", word)


def proper_name(text: str) -> list:
    """The proper name in a mention, as its words without titles: "Dr. Bakker, the lab supervisor" -> ["Bakker"],
    "his colleague Tom" -> ["Tom"], "Emma's mother" -> [] (a possessive name is not the person). The first capitalised
    run counts; the part after a comma is usually a description."""
    head = str(text).split(",")[0]
    words = tokens(head)
    runs, run, after_of, previous = [], [], False, ""
    for index, word in enumerate(words):
        bare = word.rstrip(".")
        following = words[index + 1] if index + 1 < len(words) else ""
        if bare.lower() in NAME_PARTICLES and (NAME_TOKEN.match(following) or following.lower() in NAME_PARTICLES) \
                and (run or previous.rstrip(".") in TITLES):  # "Mrs. de Boer", "Lisa van der Berg"
            if not run:
                after_of = previous == "of"
            run.append(bare.lower())
            previous = bare.lower()
            continue
        if NAME_TOKEN.match(word) and bare.lower() not in FUNCTION_WORDS and not word.endswith("'s"):
            if not run and not after_of:
                after_of = previous == "of"  # "the parents of Noah": Noah is not the person meant
            if bare.lower() not in TITLES:
                run.append(strip_possessive(bare))
            previous = bare.lower()
            continue
        if run and not after_of:
            runs.append(run)
        run, after_of = [], False
        previous = bare.lower()
    if run and not after_of:
        runs.append(run)
    # a relation word at the start of a sentence is capitalised too ("Flatmate Lotte"): drop it from the name
    for run in runs:
        name = [word for word in run if word.lower() not in RELATION_WORDS]
        if name:
            return name
    return []


def content_words(text: str) -> list:
    """The words of a mention without function words, numbers or possessive names: "her friends from secondary
    school" -> ["friends", "secondary", "school"], "Emma's mother" -> ["mother"]."""
    words = []
    for word in tokens(str(text).split(",")[0]):
        lower = word.lower().rstrip(".")
        if lower in FUNCTION_WORDS or lower.isdigit() or word.endswith("'s") or lower in TITLES:
            continue
        words.append(SYNONYMS.get(lower, lower))
    return words


def mention_key(text: str) -> tuple:
    """("name", words) for a mention with a proper name, else ("words", content words); both as frozensets."""
    name = proper_name(text)
    if name:
        return "name", frozenset(word.lower() for word in name)
    return "words", frozenset(content_words(text))


def entity_type(texts: list, has_name: bool) -> str:
    words = {word.lower() for text in texts for word in tokens(text)}
    if words & ANIMAL_WORDS:  # "her dog Max"
        return "animal"
    if has_name:
        return "person"
    if words & GROUP_WORDS or words & NUMBER_WORDS or any(re.search(r"\d", text) for text in texts):
        return "group"
    heads = [content_words(text)[-1] for text in texts if content_words(text)]
    if heads and all(head.endswith("s") and not head.endswith("ss") for head in heads):  # "client representatives"
        return "group"
    return "person"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "entity"


# ---------------------------------------------------------------------------------------------------------------------
# All mentions of a day -> chains
# ---------------------------------------------------------------------------------------------------------------------

def get_mentions(day: dict, roles=COREFERENCE_ROLES) -> list:
    """(event key, field, mention) for every who / with_whom value of every event, in event order."""
    mentions = []
    for key, event in day.items():
        if not key.startswith("event") or not isinstance(event, dict):
            continue
        for role in roles:
            values = event.get(role) or []
            for value in values if isinstance(values, list) else [values]:
                if str(value).strip() and not PLACEHOLDER.match(str(value)):
                    mentions.append((key, role, str(value)))
    return mentions


def merge_aliases(keys: list) -> dict:
    """key -> the key it is merged into. A key that is a strict subset of exactly one other key (of the same kind)
    joins that key; the target is followed to the end ("Tom" -> "Tom Smith" -> "Tom Smith Jr")."""
    target = {}
    for key in keys:
        kind, words = key
        if not words:
            continue
        bigger = [other for other in keys if other[0] == kind and words < other[1]]
        # only the smallest supersets: "Tom" with "Tom Smith" and "Tom Smith Jr" is not ambiguous
        smallest = [other for other in bigger if not any(o[1] < other[1] for o in bigger)]
        if len(smallest) == 1:
            target[key] = smallest[0]
    resolved = {}
    for key in keys:
        seen, current = {key}, key
        while current in target and target[current] not in seen:
            current = target[current]
            seen.add(current)
        resolved[key] = current
    return resolved


def other_owner(text: str, narrator: str = ""):
    """The name of someone else the mention belongs to: "the parents of Noah" / "Noah's parents" -> "Noah"."""
    match = re.search(r"\bof\s+([A-Z][\w-]*)", str(text)) or re.search(r"\b([A-Z][\w-]*)'s\b", str(text))
    if match and match.group(1).lower() != str(narrator).lower() and match.group(1).lower() not in FUNCTION_WORDS:
        return match.group(1)
    return None


def name_of(texts: list, kind: str, words: frozenset, narrator: str) -> str:
    """A readable name: the proper name as written ("Dr. Bakker" keeps its title), or "<narrator>'s mother" for a
    relation with a possessive, else the content words ("fellow students")."""
    if kind == "name":
        longest = max(texts, key=lambda text: len(proper_name(text)))
        head = longest.split(",")[0]
        words_in_order = [w for w in tokens(head) if w.rstrip(".").lower() in words or w.rstrip(".").lower() in TITLES]
        title_and_name = []
        for word in words_in_order:
            if word.rstrip(".").lower() in TITLES and title_and_name:
                continue
            title_and_name.append(word)
        # drop a trailing title-only word ("Dr" with no name after it cannot happen, the key has a name)
        return " ".join(title_and_name) or longest
    owned = [text for text in texts if other_owner(text, narrator)]
    if owned:  # "the parents of Noah" stays as it is, without the article
        return re.sub(r"^(the|a|an)\s+", "", max(owned, key=len).strip(), flags=re.IGNORECASE)
    longest = max(texts, key=lambda text: len(content_words(text)))
    core = " ".join(content_words(longest)) or longest
    possessive = re.match(r"^(her|his|their|my)\b", longest.strip(), re.IGNORECASE)
    if possessive and narrator and set(content_words(longest)) & RELATION_WORDS:
        return f"{narrator}'s {core}"
    return core


def description_of(texts: list, narrator: str, is_narrator: bool) -> str:
    if is_narrator:
        return "the narrator"
    # "Mr. Peters, the head teacher": the words after the comma describe the person best
    after_comma = [text.split(",", 1)[1].strip() for text in texts if "," in text]
    if after_comma:
        return after_comma[0]
    owners = [other_owner(text, narrator) for text in texts if other_owner(text, narrator)]
    if owners:  # the relation is to someone else, not to the narrator
        return f"related to {owners[0]}"
    relations = []
    for text in texts:
        for word in content_words(text):
            if word in RELATION_WORDS and word not in relations:
                relations.append(word)
    if relations:
        return f"{narrator}'s {' / '.join(relations)}" if narrator else " / ".join(relations)
    return ""


def find_entity(chains: list, name: str):
    """The entity_id of the chain that `name` refers to ("Lotte" -> the chain with "flatmate Lotte"), or None.
    A name matches a chain when its key equals a mention's key or is part of exactly one chain's keys."""
    key = mention_key(name)
    if not key[1]:
        return None
    exact, partial = [], []
    for chain in chains:
        keys = {mention_key(mention["mention"]) for mention in chain.get("mentions", [])}
        keys.add(mention_key(chain.get("name", "")))
        if key in keys:
            exact.append(chain["entity_id"])
        elif any(other[0] == key[0] and key[1] < other[1] for other in keys):
            partial.append(chain["entity_id"])
    candidates = exact or partial
    return candidates[0] if len(candidates) == 1 else None


def person_entities(chains: list, names: dict) -> dict:
    """For the robot's photo people: {person_id: the name the user gave} -> {person_id: entity_id}. People whose
    name matches no chain (or more than one) are left out."""
    result = {}
    for person_id, name in names.items():
        entity_id = find_entity(chains, name) if name else None
        if entity_id:
            result[person_id] = entity_id
    return result


def build_chains(day: dict, narrator: str = None, roles=COREFERENCE_ROLES) -> list:
    """The coreference chains of a day in the course format. narrator: the name of the user; by default the most
    frequent value of who. Mentions without any key (e.g. "") are skipped."""
    mentions = get_mentions(day, roles)
    if not mentions:
        return []
    if not narrator:
        whos = [text for _, role, text in mentions if role == "who"]
        narrator = max(set(whos), key=whos.count) if whos else ""
    narrator_key = mention_key(narrator) if narrator else None

    keyed = []
    for event, role, text in mentions:
        key = mention_key(text)
        if role == "who" or (narrator_key and key == narrator_key):
            key = ("narrator", frozenset())
        if key[0] != "narrator" and not key[1]:
            continue
        keyed.append((key, event, role, text))

    keys = list(OrderedDict.fromkeys(key for key, *_ in keyed if key[0] != "narrator"))
    merged = merge_aliases(keys)
    groups = OrderedDict()
    for key, event, role, text in keyed:
        groups.setdefault(merged.get(key, key), []).append((event, role, text))

    chains, used_ids = [], set()
    for (kind, words), members in groups.items():
        texts = [text for _, _, text in members]
        is_narrator = kind == "narrator"
        name = narrator if is_narrator and narrator else name_of(texts, kind, words, narrator)
        entity_id = slug(name)
        while entity_id in used_ids:
            entity_id += "_2"
        used_ids.add(entity_id)
        chains.append({"entity_id": entity_id, "name": name,
                       "type": "person" if is_narrator else entity_type(texts, kind == "name"),
                       "description": description_of(texts, narrator, is_narrator),
                       "mentions": [{"event": event, "field": role, "mention": text}
                                    for event, role, text in members]})
    return chains
