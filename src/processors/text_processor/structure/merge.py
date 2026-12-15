""" One record per person (or firm) per deed: deterministic merging of the party mentions of the linker.

    Two person mentions are the same person when their surnames match (exactly, or one edit apart for long names, OCR)
    and their given names are compatible (equal, an initial matching the first letter, `J.-B.` ~ `Jean-Baptiste`, or
    missing on one side). Never merged: different generation markers (`père` / `fils` / `aîné` / `jeune`) or
    different cities (`Charles Delcourt, industriel, Malines` vs `Charles Delcourt, propriétaire à Ath`). A mention
    without given names (`M. Michel, … prénommé`, signature `Niemants`) joins a person only if exactly one person is
    compatible; mentions compatible with two different persons stay apart. Firms merge on their name without the
    legal form and the `et Cie` ending.

    A widow (`Mme Hélène Eyckholt, … veuve de M. Horace Choisy`) is also `Mme veuve Choisy` and `Veuve Choisy-Eyckholt`
    (married name, then her own): the linker gives her `married_name`, and a female mention with that surname joins
    her. Men and women never merge.

    A full name compatible with two persons that conflict (two `Charles Delcourt`, of Malines and of Ath; `père` /
    `fils`) is held apart. In a share subscription list, which follows the order of the comparants, it is resolved by
    its neighbours: the candidate listed next to a neighbour among the comparants is the one (`3° Michel, 4° Charles
    Delcourt, 5° Henri Delcourt` -> `Michel, Charles Delcourt père, Henri Delcourt`); then `père` / `fils` by
    elimination. Unresolved, the mention stays apart with its `possible_persons`.

    Across deeds the same question becomes real record linkage (many records, same names): a job for Splink later,
    with these merged records as input.
"""

import re
import unicodedata

from src.utils.gliner_utils.conventions import same_given_name

PARTICLES = {"de", "van", "der", "den", "du", "des", "le", "la", "ten", "ter", "vande", "vander", "d'", "t'", "von"}
GENERATION = {"pere": "père", "père": "père", "fils": "fils", "aine": "aîné", "aîné": "aîné", "jeune": "jeune",
              "junior": "fils", "jr": "fils", "jr.": "fils", "senior": "père", "sr": "père"}
TITLE = re.compile(r"^(?:m|mm|mme|mlle|me|mc|dr|mr|mrs|messieurs|monsieur|madame|mademoiselle|veuve|vve|baron|comte|"
                   r"chevalier|vicomte|jhr)\.?$", re.IGNORECASE)
FEMALE_NAME = re.compile(r"^(?:veuve|vve|mme|madame|mlle|mademoiselle|[ée]pouse|epse|wwe|weduwe|echtgenoote?)\b", re.IGNORECASE)
LIST_FIELDS = ("occupation", "role", "shares", "votes", "security", "share_value", "roles", "distinctions")
SINGLE_FIELDS = ("title", "gender", "married_name", "city", "city_qualifier", "street_address", "arrondissement",
                 "province", "country")


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


# `Jean, dit Joseph Massart`, `Pieter, genaamd Piet Janssens`: the name he is known by; not part of his name
ALIAS = re.compile(r",?\s+((?:dit|dite|genaamd|gezegd|alias)\s+[A-ZÀ-Ý][\wà-ÿ'’-]*)(?=\s+\S)")


def alias_of(name: str) -> str | None:
    m = ALIAS.search(name)
    return m.group(1) if m else None


def repair(name: str) -> str:
    """ An OCR line break inside a word (`Jean-Bap, tisse Peeters`): a comma followed by a lowercase word. An alias
        (`Jean, dit Joseph Massart`) is left out: `Jean Massart`. """
    name = ALIAS.sub("", name)
    name = re.sub(r"(\w),\s+(?!(?:de|du|des|van|der|den|von|le|la|les|et)\b)([a-zà-ÿ]{2,})", r"\1\2", name)
    # an OCR space inside a surname (`Théodore Fres sont`): a short lowercase fragment that is no particle and ends the
    # name (not an occupation after it: `Niemants avocat`)
    return re.sub(r"\b([A-ZÀ-Ý][a-zà-ÿ]{2,})\s+(?!(?:de|du|des|van|der|den|le|la|ter|ten|von|et|fils|père|aîné|jeune|"
                  r"veuve|dit|dite)\b)([a-zà-ÿ]{2,4})$", r"\1\2", name)


def parse_name(name: str) -> dict:
    """ {given: [names or initials], surname: str, generation: str | None} of a person name. """
    name = repair(name)
    # a compound with a particle (`R. Peters-De Joncker`): one surname
    name = re.sub(r"(-(?:[Dd]e|[Vv]an|[Ll]e|[Ll]a|[Dd]u|[Dd]er|[Dd]en))\s+(?=[A-ZÀ-Ý])", r"\1", name)
    words = [w for w in re.split(r"[\s,]+", name.strip()) if w]
    while words and TITLE.match(words[0]):
        words = words[1:]
    generation = None
    while words and fold(words[-1]).strip(".") in GENERATION:
        generation = GENERATION[fold(words[-1]).strip(".")]
        words = words[:-1]
    if not words:
        return {"given": [], "surname": "", "generation": generation}
    # `Laloux, Edmond` (surname first, as in lists): the comma decides
    if "," in name and len(name.split(",")) == 2 and name.split(",")[1].strip():
        surname_part, given_part = name.split(",")
        words = given_part.split() + surname_part.split()
    i = len(words) - 1
    while i > 0 and fold(words[i - 1]).strip(".") in PARTICLES:
        i -= 1
    surname = fold(" ".join(words[i:]))
    given = []
    for w in words[:i]:
        given += [p for p in re.split(r"-", fold(w)) if p.strip(".")]
    return {"given": given, "surname": re.sub(r"[\s'’.-]", "", surname), "generation": generation,
            "surname_text": " ".join(words[i:])}


def surname_text(name: str) -> str:
    """ The surname as written (`Horace-Charles Choisy` -> `Choisy`). """
    return parse_name(name)["surname_text"]


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def given_compatible(a: list[str], b: list[str]) -> bool:
    if a and b and len(a) > 1 and len(b) > 1 and a[-1] == b[-1] and len(a[-1].strip(".")) > 2 and \
            _given_compatible(a[:-1], b[:-1]):  # `Gustave-Egide Paumier du Verger` / `G. PAUMIER DU VERGER`: the word
        return True  # before the particle is part of the surname
    return _given_compatible(a, b)


def _given_compatible(a: list[str], b: list[str]) -> bool:
    if not a or not b:
        return True
    initial = lambda g: len(g.strip(".")) == 1
    for x, y in ((a, b), (b, a)):  # `E.-A.` and `Ernest-Barthélemy-Auguste`: the initials of some of the names, in order
        if len(x) < len(y) and all(initial(g) for g in x) and not any(initial(g) for g in y):
            rest = iter(g[0] for g in y)
            if x[0][0] == y[0][0] and all(any(c == g[0] for c in rest) for g in x):
                return True
            rest = iter(g[0] for g in y[1:])  # `J. Charles` signs for `Sébastien-Joseph Charles` (known as Joseph);
            if all(any(c == g[0] for c in rest) for g in x):  # an ambiguity with another person stays unresolved
                return True
    for x, y in zip(a, b):
        x, y = x.strip("."), y.strip(".")
        if len(x) == 1 or len(y) == 1 or x.endswith(".") or y.endswith("."):  # an initial (`J.`, `Ch.`)
            if x[0] != y[0]:
                return False
        elif x != y and edit_distance(x, y) > 1 and not (x.startswith(y) or y.startswith(x)) and \
                not same_given_name(fold(x), fold(y)):  # `CARL. SIEGER` signs for `Charles Sieger`
            return False
    return True


def same_surname(a: str, b: str) -> bool:
    return bool(a and b) and (a == b or (min(len(a), len(b)) >= 6 and edit_distance(a, b) <= 1))


def compound(a: dict, b: dict) -> bool:
    """ `Henri De Cocq` ~ `Henri De Cocq-Francq`: a double surname, same given names. """
    sa, sb = a["_name"]["surname"], b["_name"]["surname"]
    raw = lambda m: fold(m["name"]["text"])
    return bool(a["_name"]["given"]) and bool(b["_name"]["given"]) and \
        given_compatible(a["_name"]["given"], b["_name"]["given"]) and (
        (sb.startswith(sa) and "-" in raw(b)) or (sa.startswith(sb) and "-" in raw(a)))


def full(given: list[str]) -> list[str]:
    """ The given names written out (not initials such as `J.`, `Ch.`, `Max.`). """
    return [g for g in given if not g.endswith(".") and len(g) > 2]


def is_notary(m: dict) -> bool:
    return any(re.search(r"(?i)notai|notaris", v["text"]) for v in m.get("occupation") or []) or \
        "notary" in (m.get("roles") or [])


def initials_subset(a: list[str], b: list[str]) -> bool:
    """ `D.` and `F.-D.`: the initials of one are among those of the other (a notary signs with one of his names). """
    ia, ib = {g[0] for g in a if g}, {g[0] for g in b if g}
    return bool(ia and ib) and (ia <= ib or ib <= ia)


def compatible(a: dict, b: dict) -> bool:
    """ Whether two person records (with parsed `_name`) can be the same person. """
    na, nb = a["_name"], b["_name"]
    if is_notary(a) and is_notary(b) and same_surname(na["surname"], nb["surname"]) and \
            (not na["given"] or not nb["given"] or initials_subset(na["given"], nb["given"])):
        return True  # the notary of the deed under his signature variants (`D. De Keersmaecker`, `F.-D. …`)
    fa, fb = full(na["given"]), full(nb["given"])
    near = bool(fa) and fa[:1] == fb[:1] and min(len(na["surname"]), len(nb["surname"])) >= 6 and \
        edit_distance(na["surname"], nb["surname"]) <= 2  # `François Decamp` ~ `François Descamps` (OCR, spelling)
    if not same_surname(na["surname"], nb["surname"]) and not compound(a, b) and not near:
        return False
    if a.get("gender") and b.get("gender") and a["gender"] != b["gender"]:
        return False
    if na["generation"] and nb["generation"] and na["generation"] != nb["generation"]:
        return False
    if a.get("city") and b.get("city") and fold(a["city"]["text"]) != fold(b["city"]["text"]):
        return False
    return given_compatible(na["given"], nb["given"]) or initials_cover(na, nb)


def initials_cover(na: dict, nb: dict) -> bool:
    """ `J.-F. Capon-Liegeois` (a signature) and `François Capon-Liegeois`: one side only initials, the other's given
        names among them, the surname long or compound (rare enough to identify). """
    initial = lambda g: g.endswith(".") or len(g.strip(".")) == 1
    if len(na["surname"]) < 8 or not na["given"] or not nb["given"]:
        return False
    for x, y in ((na, nb), (nb, na)):
        if all(initial(g) for g in x["given"]) and not any(initial(g) for g in y["given"]):
            return {g.strip(".")[0] for g in y["given"]} <= {g.strip(".")[0] for g in x["given"]}
    return False


def firm_key(name: str) -> str:
    from src.utils.gliner_utils.conventions import firm_suffix
    s = fold(firm_suffix(name))
    s = re.sub(r"^(?:la\s+)?(?:soci[eé]t[eé](?:\s+en\s+(?:commandite(?:\s+simple|\s+par\s+actions)?|nom\s+collectif))?|"
               r"firme|maison)\s+", "", s)
    s = re.sub(r"^(?:mm?|mme|messieurs|monsieur)\.?\s+", "", s)  # `M. Ledent & C°`: an honorific, no part of the name
    # `George Ratz et Cie, commissionnaires-expéditeurs`: what follows `et Cie` is no part of the name
    s = re.sub(r"\s*(?:et|&)\s*(?:cie|compagnie|c\b|c°|co)\.?(?:\s*,.*)?$", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        self.parent[self.find(i)] = self.find(j)

    def groups(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            out.setdefault(self.find(i), []).append(i)
        return out


def is_female(m: dict) -> bool:
    return m.get("gender") == "female" or bool(FEMALE_NAME.match(m["name"]["text"].strip()))


def widow_alias(m: dict, woman: dict) -> bool:
    """ `veuve Choisy` / `Veuve Choisy-Eyckholt` is the woman with married name Choisy (and own surname Eyckholt). """
    married = re.sub(r"[\s'’.-]", "", fold(woman.get("married_name") or ""))
    own = woman["_name"]["surname"]
    s = m["_name"]["surname"]
    alias = not m["_name"]["given"] or m.get("widow_prefix")  # not a daughter or a sister-in-law with a first name
    if woman.get("wife_alias"):  # a wife (not a widow): `Epouse PERIN-THIRY` only; a bare `Goethals-Morin` is the husband
        alias = m.get("widow_prefix")
    return bool(married) and bool(alias) and is_female(m) and s in (married, married + own, own + married)


def cluster(mentions: list[dict], skip: set[int]) -> UnionFind:
    """ Union-find over the mentions not in `skip` (those stay on their own). """
    uf = UnionFind(len(mentions))
    named = [i for i, m in enumerate(mentions) if m["type"] == "person" and m["_name"]["given"] and i not in skip]
    bare = [i for i, m in enumerate(mentions) if m["type"] == "person" and not m["_name"]["given"] and i not in skip]
    generations = lambda i: {mentions[j]["_name"]["generation"] for j in named if j != i
                             and mentions[j]["_name"]["generation"] and compatible(mentions[i], mentions[j])}
    ambiguous = {i for i in named if not mentions[i]["_name"]["generation"] and len(generations(i)) > 1}
    for x, i in enumerate(named):  # full names first: transitive merges stay consistent with the conflict checks
        for j in named[x + 1:]:
            marked = bool(mentions[i]["_name"]["generation"]) != bool(mentions[j]["_name"]["generation"])
            if marked and (i in ambiguous or j in ambiguous):
                continue  # `Charles Delcourt` when both `père` and `fils` exist: which one is unknown
            if compatible(mentions[i], mentions[j]) and all(
                    compatible(mentions[k], mentions[l]) for k in members(uf.find(i), uf.parent, uf.find)
                    for l in members(uf.find(j), uf.parent, uf.find)):
                uf.union(i, j)
    widows = [j for j in named if mentions[j].get("married_name")]
    aliased = set()
    for i in bare + named:  # a widow under her married name, before the bare-surname rule
        if mentions[i].get("married_name"):
            continue
        roots = {uf.find(j) for j in widows if widow_alias(mentions[i], mentions[j])}
        if len(roots) == 1:
            uf.union(i, roots.pop())
            aliased.add(i)
    for i in bare:  # `ledit M. Choisy`: the most recent compatible full name before it
        if mentions[i].get("anaphor") and i not in aliased:
            earlier = [j for j in named if j < i and compatible(mentions[i], mentions[j])]
            if earlier:
                uf.union(i, earlier[-1])
                aliased.add(i)
    for i in bare:  # a bare surname joins exactly one compatible person, or stays on its own
        if i in aliased:
            continue
        roots = {uf.find(j) for j in named if compatible(mentions[i], mentions[j])}
        if len(roots) == 1:
            uf.union(i, roots.pop())
        elif not roots:  # no full name with that surname: bare mentions of it are one person
            for j in bare:
                if j < i and uf.find(j) not in {uf.find(k) for k in named} and compatible(mentions[i], mentions[j]):
                    uf.union(i, j)
                    break
        else:  # several persons fit (`MM. Devillez`, `Devillez père et fils`): one unresolved reference per name
            mentions[i]["_ambiguous"] = True
            for j in bare:
                if j < i and mentions[j].get("_ambiguous") and compatible(mentions[i], mentions[j]) and \
                        mentions[j]["_name"]["surname"] == mentions[i]["_name"]["surname"]:
                    uf.union(i, j)
                    break
    firms = {}
    for i, m in enumerate(mentions):
        if m["type"] == "organisation" and i not in skip:
            key = firm_key(m["name"]["text"])
            if key in firms:
                uf.union(i, firms[key])
            else:
                firms[key] = i
    return uf


def candidates(mentions: list[dict], i: int, groups: dict[int, list[int]], exclude: set[int]) -> list[int]:
    """ Roots of the groups (other than i, without the mentions in `exclude`) with a full name that i is compatible
        with (a group of bare surnames is no evidence of a second person). """
    out = []
    for root, ids in groups.items():
        ids = [k for k in ids if k != i and k not in exclude]
        if ids and all(mentions[k]["type"] == "person" for k in ids) and \
                any(mentions[k]["_name"]["given"] for k in ids) and \
                all(compatible(mentions[i], mentions[k]) for k in ids):
            out.append(root)
    return out


def resolve_by_list(mentions: list[dict], uf: UnionFind, held: set[int]) -> dict[int, str]:
    """ Held-apart mentions in a share subscription list, resolved by the order of the comparants (see the module
        docstring); then generation markers by elimination. -> {mention: how}. """
    founders = [k for k, m in enumerate(mentions) if "founder" in (m.get("roles") or []) and k not in held]
    rank = {k: r for r, k in enumerate(founders)}
    ranks = lambda root: {rank[k] for k in members(root, uf.parent, uf.find) if k in rank}
    runs, run = [], []
    for k, m in enumerate(mentions):  # consecutive mentions holding shares: the subscription list
        if m.get("shares"):
            run.append(k)
        else:
            if len(run) > 2:
                runs.append(run)
            run = []
    if len(run) > 2:
        runs.append(run)
    resolved: dict[int, str] = {}

    def anchored(i):
        return [r for r in candidates(mentions, i, uf.groups(), held) if ranks(r)]

    for run in runs:
        for x, i in enumerate(run):
            if i not in held:
                continue
            near = [next((k for k in reversed(run[:x]) if k not in held or k in resolved), None),
                    next((k for k in run[x + 1:] if k not in held or k in resolved), None)]
            around = set().union(*(ranks(uf.find(k)) for k in near if k is not None))
            fits = [r for r in anchored(i) if any(abs(a - b) == 1 for a in ranks(r) for b in around)]
            if len(fits) == 1:
                uf.union(i, fits[0])
                resolved[i] = "list_order"
    changed = True
    while changed:  # `père` placed: `fils` is the other one
        changed = False
        for i in held - set(resolved):
            g = mentions[i]["_name"]["generation"]
            if not g:
                continue
            cands = anchored(i)
            left = [r for r in cands if not any(mentions[k]["_name"] and mentions[k]["_name"]["generation"] not in
                                                (None, g) for k in members(r, uf.parent, uf.find))]
            if len(cands) > 1 and len(left) == 1:
                uf.union(i, left[0])
                resolved[i] = "elimination"
                changed = True
    return resolved


def merge_parties(mentions: list[dict]) -> tuple[list[dict], list[int]]:
    """ (persons, mention index -> person index). A person keeps every mention in `mentions` and the union of their
        attributes; a single-valued field keeps its first value and lists the others in `conflicts`. """
    for m in mentions:
        m["_name"] = parse_name(m["name"]["text"]) if m["type"] == "person" else None
    first = cluster(mentions, set())
    groups = first.groups()
    held = {i for i, m in enumerate(mentions) if m["type"] == "person" and m["_name"]["given"] and not m.get("city")
            and len(candidates(mentions, i, groups, set())) > 1}  # compatible with two persons that conflict
    uf = cluster(mentions, held)
    resolved = resolve_by_list(mentions, uf, held)
    for i in sorted(held - set(resolved)):  # one candidate left once the others are apart: an ordinary merge
        cands = candidates(mentions, i, uf.groups(), held - set(resolved))
        if len(cands) == 1:
            uf.union(i, cands[0])
            resolved[i] = "single"
    for i, how in resolved.items():
        if how != "single":
            mentions[i]["resolved_by"] = how
    groups = uf.groups()
    persons, index, root_index = [], [0] * len(mentions), {}
    for root, ids in sorted(groups.items(), key=lambda kv: min(kv[1])):
        root_index[root] = len(persons)
        for i in ids:
            index[i] = len(persons)
        persons.append(combine([mentions[i] for i in ids]))
    ambiguous = {i for i, m in enumerate(mentions) if m.get("_ambiguous")}
    for i in (held - set(resolved)) | ambiguous:
        own = uf.find(i)
        possible = sorted({root_index[r] for r in candidates(mentions, i, groups, held | ambiguous) if r != own})
        if possible:
            persons[index[i]]["possible_persons"] = sorted(set(persons[index[i]].get("possible_persons", [])) | set(possible))
            mentions[i]["possible_persons"] = possible
    for m in mentions:
        m.pop("_name", None)
        m.pop("widow_prefix", None)
        m.pop("wife_alias", None)
        m.pop("anaphor", None)
        m.pop("_ambiguous", None)
    return persons, index


def members(root, parent, find):
    return [i for i in range(len(parent)) if find(i) == root]


HONORIFIC_PLURAL = {"mm": "m", "messieurs": "m", "monsieur": "m", "mr": "m", "sieur": "m", "sieurs": "m",
                    "mmes": "mme", "mesdames": "mme", "madame": "mme", "mlles": "mlle", "mesdemoiselles": "mlle",
                    "mademoiselle": "mlle", "drs": "dr", "docteur": "dr", "maître": "me", "maîtres": "me",
                    "bon": "baron", "bonne": "baronne", "cte": "comte", "ctesse": "comtesse", "chev": "chevalier"}


def honorific_key(title: str) -> str:
    """ An honorific for comparing: lowercase, without dots or OCR braces, the plural and the written-out form as the
        abbreviation (`MM.` = `Monsieur` = `M.`, `M^{mes}` = `Madame` = `Mme`, `MMes` = `Maître` = `Me`, `Bon` = `baron`). """
    if re.fullmatch(r"\s*MMes\.?\s*", title):  # `MMes` (Maîtres) is the plural of `Me`, not `Mmes` (Mesdames)
        return "me"
    key = re.sub(r"[\s.^{}]", "", title.lower())
    return HONORIFIC_PLURAL.get(key, key)


def combine(group: list[dict]) -> dict:
    # the display name: most given names written out (`Alphonse Volant`, not `A.-D. Volant`; `Max Leroy`, not `Max.`)
    # her own name before the one she signs under her husband's (`Epouse PERIN-THIRY`, `Veuve Choisy-Eyckholt`)
    best = max(group, key=lambda m: (not re.match(r"(?i)(?:veuve|vve|weduwe|wwe|[ée]pouse|epse|echtgenoote?)\b", m["name"]["text"]),
                                     len(full(m["_name"]["given"])) if m["_name"] else 0,
                                     len(m["_name"]["given"]) if m["_name"] else 0,
                                     not re.search(r"\.\s", m["name"]["text"]), len(m["name"]["text"])))
    person = {"type": group[0]["type"], "name": best["name"],
              "name_variants": sorted({m["name"]["text"] for m in group}), "conflicts": {}}
    for field in SINGLE_FIELDS:
        values = [m[field] for m in group if m.get(field)]
        person[field] = values[0] if values else None
        text = lambda v: v["text"] if isinstance(v, dict) and "text" in v else str(v)
        # the same value written differently is no conflict: `MM.` (plural of `M.`), `n° 1 bis` / `n°1 bis`
        same = (lambda v: honorific_key(text(v))) if field == "title" else \
            (lambda v: re.sub(r"\W|\bnum[ée]ros?\b|\bn[°ºo]s?(?=\s*\d)", "", fold(text(v))))
        first = same(values[0]) if values else None
        others = sorted({text(v) for v in values[1:] if same(v) != first})
        if others:
            person["conflicts"][field] = others
    for field in LIST_FIELDS:
        seen, merged = set(), []
        for m in group:
            for v in m.get(field) or []:
                key = (v["start"], v["end"]) if isinstance(v, dict) and "start" in v else \
                    (v.get("text") if isinstance(v, dict) else v)
                if key not in seen:
                    seen.add(key)
                    merged.append(v)
        person[field] = merged
    if len(person["roles"]) > 1:  # `mentioned` only when there is no other role
        person["roles"] = [r for r in person["roles"] if r != "mentioned"]
    person["mentions"] = [m["name"] for m in group]
    return person
