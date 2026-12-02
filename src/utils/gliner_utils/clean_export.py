""" Writes a copy of a Label Studio NER export with the annotation conventions (conventions.py) applied, for re-import
    into Label Studio and for scoring. Every annotation of a task is cleaned, so agreement can be measured again.

    Fixes, in this order, per annotation:
      whitespace   spans lose leading and trailing whitespace (all types)
      article      occupations and positions lose their article (`le receveur` -> `receveur`)
      period       an `M` / `MM` / `Mr` honorific is extended over the `.` that follows it; a `.`-only honorific is
                   dropped (merged into the honorific before it, or a stray label)
      combined     a combined title is split into its titles (`M. le baron` -> `M.` + `baron`, `le` unlabelled)
      title        a person span starting with a title is split: the person loses it, an honorific_title is added
      relabel      a person-type span whose head word is in the LEXICON gets the lexicon type
      qualifier    an occupation or position is extended over a qualifier that follows it (`administrateur délégué`)
      added        an occurrence of a lexicon word that no span covers gets a new span (origin "manual")
    Spans whose offsets and text already disagree are left alone; they go to a review list together with the honorific
    labels that look like names or initials and the combined ones a rule can't split (`duc de Brissac`).

    uv run python -m src.utils.gliner_utils.clean_export EXPORT [--out PATH] [--review PATH]
"""

import argparse
import json
import re
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from src.utils.gliner_utils.paths import ADDITIONS

from src.utils.gliner_utils.conventions import (BARE_SOCIETE, BODY_WORD, COURT, COURT_NAME, NOT_AN_ORG,
                                                OFFICE_ABBREVIATION, OFFICE_WORD, clean_org_name, in_office_bracket,
                                                legal_prefix_start, longest, DUTCH_COURT, is_firm, org_relabel,
                                                ARCHIVE_REF, archive_span, deed_span, legal_act_span,
                                                CAPITAL_KIND, CLOCK_TIME, DURATION, MONEY, NOT_CAPITAL_KIND,
                                                PERCENT, SECURITY, VOTES, bare_parts, date_span, money_kind,
                                                period_kind, shares_end, is_security_mention, TO_FOUR,
                                                amount_span, quantity_span, capital_mention,
                                                body_end, court_start, seat_with_place, unquote,
                                                LEXICON, LEXICON_WORD, NATIONALITY, PERSON_TYPES,
                                                PLACE_CUE, TITLE, TITLE_WORD, clean_street, strip_bracket,
                                                is_role_mention, lexicon_type, qualifier_end,
                                                split_titles, strip_article)

DEFAULT_REVIEW_DIR = Path("output/gold_audit")
BLOCKING = {"city", "country", "person", "honorific_title", "occupation", "corporate_position", "broken"}
SHORT_TITLES = {"m", "mm", "mr"}
KNOWN_TITLES = TITLE_WORD


def label_of(r: dict) -> str:
    return (r["value"].get("labels") or [""])[0]


def consistent(r: dict, text: str) -> bool:
    v = r["value"]
    return text[v["start"]:v["end"]] == v.get("text", "").replace("\\n", "\n")


def set_span(r: dict, text: str, start: int, end: int) -> None:
    r["value"]["start"], r["value"]["end"], r["value"]["text"] = start, end, text[start:end]


def new_result(template: dict | None, text: str, start: int, end: int, label: str) -> dict:
    return {"id": uuid.uuid4().hex[:10], "type": "labels", "origin": "manual",
            "from_name": (template or {}).get("from_name", "label"), "to_name": (template or {}).get("to_name", "text"),
            "value": {"start": start, "end": end, "text": text[start:end], "labels": [label]}}


def place_names(tasks: list[dict], min_count: int = 3, min_share: float = 0.9) -> dict[str, set[str]]:
    """ city / country -> the names labelled as it at least min_count times in the latest annotations, and as that
        type in at least min_share of their exact labels (so `Namur` the city, not a surname that is once a city). """
    as_type, total = Counter(), Counter()
    for task in tasks:
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        for r in (done[-1]["result"] if done else []):
            if r.get("type") != "labels":
                continue
            label, name = label_of(r), strip_bracket(r["value"].get("text", "").strip()).strip(" ,.")
            total[name] += 1
            if label in ("city", "country") and not NATIONALITY.match(name):
                as_type[(label, name)] += 1
    return {label: {n for (l, n), c in as_type.items() if l == label and c >= min_count and len(n) > 2
                    and c / total[n] >= min_share} for label in ("city", "country")}


def clean_annotation(annotation: dict, text: str, stats: Counter, examples: dict,
                     places: dict[str, set[str]] | None = None) -> None:
    results = annotation.get("result", [])
    labels = [r for r in results if r.get("type") == "labels" and consistent(r, text)]
    referenced = {r.get(k) for r in results if r.get("type") == "relation" for k in ("from_id", "to_id")}
    template = labels[0] if labels else None
    drop: set[int] = set()
    added: list[dict] = []

    def note(kind: str, label: str, before: str, after: str) -> None:
        stats[(kind, label)] += 1
        if len(examples[(kind, label)]) < 4:
            examples[(kind, label)].append(f"{before!r} -> {after!r}")

    # whitespace and article
    for r in labels:
        v, label = r["value"], label_of(r)
        before = v["text"]
        span = text[v["start"]:v["end"]]
        if not span.strip():
            continue
        start, end = v["start"] + len(span) - len(span.lstrip()), v["end"] - (len(span) - len(span.rstrip()))
        if (start, end) != (v["start"], v["end"]):
            set_span(r, text, start, end)
            stats[("whitespace", label)] += 1
        stripped, new_start = strip_article(label, text[start:end], start)
        if new_start != start:
            set_span(r, text, new_start, end)
            note("article", label, before, r["value"]["text"])

    # honorific period
    honorifics = sorted((r for r in labels if label_of(r) == "honorific_title"), key=lambda r: r["value"]["start"])
    for r in honorifics:
        v = r["value"]
        if id(r) in drop:
            continue
        if v["text"].lower() in SHORT_TITLES and text[v["end"]:v["end"] + 1] == ".":
            dot = next((o for o in honorifics if o["value"]["start"] == v["end"] and o["value"]["text"] == "."), None)
            if dot is not None and dot.get("id") not in referenced:
                drop.add(id(dot))
                stats[("period: '.' span merged", "honorific_title")] += 1
            set_span(r, text, v["start"], v["end"] + 1)
            note("period", "honorific_title", v["text"][:-1], v["text"])
    for r in honorifics:
        if id(r) not in drop and r["value"]["text"].strip(" .") == "" and r.get("id") not in referenced:
            drop.add(id(r))
            stats[("period: stray '.' dropped", "honorific_title")] += 1

    # combined titles
    for r in honorifics:
        if id(r) in drop:
            continue
        v = r["value"]
        parts = split_titles(v["text"])
        if not parts:
            continue
        start, before = v["start"], v["text"]
        set_span(r, text, start + parts[0][0], start + parts[0][1])
        for s, e in parts[1:]:
            added.append(new_result(template, text, start + s, start + e, "honorific_title"))
        note("combined title split", "honorific_title", before, " + ".join(before[s:e] for s, e in parts))

    # title inside a person span
    covered = [(r["value"]["start"], r["value"]["end"]) for r in honorifics if id(r) not in drop]
    for r in labels:
        if label_of(r) != "person":
            continue
        v = r["value"]
        match = TITLE.match(v["text"])
        rest = v["text"][match.end():].strip() if match else ""
        if not match or not rest or KNOWN_TITLES.match(rest):  # `M. M.`: no name left, for the review list
            continue
        title_start, title_end, before = v["start"], v["start"] + len(match.group(0).rstrip()), v["text"]
        set_span(r, text, v["start"] + match.end(), v["end"])
        note("title split off the person", "person", before, r["value"]["text"])
        if not any(s < title_end and title_start < e for s, e in covered):
            added.append(new_result(template, text, title_start, title_end, "honorific_title"))
            stats[("title added as honorific", "honorific_title")] += 1

    # relabel by lexicon (also a lexicon role word labelled as a body: `administrateurs` is a role)
    for r in labels:
        label = label_of(r)
        if label == "corporate_body" and LEXICON_WORD.fullmatch(r["value"]["text"].strip()):
            target = lexicon_type(r["value"]["text"])
            r["value"]["labels"] = [target]
            note(f"relabel corporate_body -> {target}", target, r["value"]["text"], target)
            continue
        if label not in PERSON_TYPES or label in ("person", "honorific_title"):
            continue
        target = lexicon_type(r["value"]["text"])
        if target and target != label:
            r["value"]["labels"] = [target]
            note(f"relabel {label} -> {target}", target, r["value"]["text"], target)

    # qualifier after a role
    taken = [(r["value"]["start"], r["value"]["end"]) for r in labels if id(r) not in drop]
    for r in labels:
        if id(r) in drop or label_of(r) not in ("occupation", "corporate_position"):
            continue
        v = r["value"]
        end = qualifier_end(text, v["end"])
        if end > v["end"] and not any(s < end and v["end"] < e for s, e in taken):
            before = v["text"]
            set_span(r, text, v["start"], end)
            note("qualifier", label_of(r), before, r["value"]["text"])

    # lexicon words nobody labelled
    spans = [(r["value"]["start"], r["value"]["end"]) for r in labels if id(r) not in drop]
    spans += [(a["value"]["start"], a["value"]["end"]) for a in added]
    broken = [(r["value"]["start"], r["value"]["end"]) for r in results
              if r.get("type") == "labels" and not consistent(r, text)]
    for match in LEXICON_WORD.finditer(text):
        s, e = match.span()
        if any(a < e and s < b for a, b in spans + broken) or not is_role_mention(text, s):
            continue
        target = LEXICON[match.group(1).lower()]
        added.append(new_result(template, text, s, e, target))
        note("added", target, text[max(0, s - 25):s].replace("\n", " ") + "[", match.group(0) + "]")

    if places is not None:
        clean_locations(labels, text, places, drop, added, referenced, template, results, note)
        clean_organisations(labels, text, drop, added, referenced, template, results, note, places)
        clean_legal(labels, text, drop, added, referenced, template, results, note)
        clean_dates(labels, text, drop, added, referenced, template, results, note)
        clean_securities(labels, text, drop, added, referenced, template, results, note)
        to_four_tags(labels, drop, added, referenced, note, text)
    annotation["result"] = [r for r in results if id(r) not in drop] + added
    if "result_count" in annotation:
        annotation["result_count"] = len(annotation["result"])


def clean_locations(labels, text, places, drop, added, referenced, template, results, note) -> None:
    """ The location conventions (conventions.py): city name only, no nationality as country, street without city
        and trailing punctuation, unlabelled place names added (also inside a court, company or street name). """
    for r in labels:
        if id(r) in drop:
            continue
        v, label = r["value"], label_of(r)
        before = v["text"]
        if label == "city" and (name := strip_bracket(before)) != before:
            set_span(r, text, v["start"], v["start"] + len(name))
            note("city bracket", label, before, r["value"]["text"])
        elif label == "country" and NATIONALITY.match(before.strip()) and r.get("id") not in referenced:
            drop.add(id(r))
            note("nationality dropped", label, before, "")
        elif label == "street_address":
            s, e = clean_street(before, places["city"])
            if (s, e) != (0, len(before)) and e > s:
                set_span(r, text, v["start"] + s, v["start"] + e)
                note("street", label, before, r["value"]["text"])
    # a place name may sit inside a longer entity (`tribunal de commerce de Bruxelles`), not across or in another place,
    # person or role
    spans = [(r["value"]["start"], r["value"]["end"], label_of(r)) for r in labels if id(r) not in drop]
    spans += [(a["value"]["start"], a["value"]["end"], label_of(a)) for a in added]
    spans += [(r["value"]["start"], r["value"]["end"], "broken") for r in results
              if r.get("type") == "labels" and not consistent(r, text)]
    for label in ("country", "city"):
        names = sorted(places[label], key=len, reverse=True)
        if not names:
            continue
        for match in re.finditer(r"(?<![\w-])(?:" + "|".join(map(re.escape, names)) + r")(?![\w-])", text):
            s, e = match.span()
            overlapping = [(a, b, l) for a, b, l in spans if a < e and s < b]
            nested = bool(overlapping) and all(a <= s and e <= b and (a, b) != (s, e) and l not in BLOCKING
                                               for a, b, l in overlapping)
            if (overlapping and not nested) or (not nested and not PLACE_CUE.search(text[max(0, s - 12):s])):
                continue
            added.append(new_result(template, text, s, e, label))
            spans.append((s, e, label))
            note("place added", label, text[max(0, s - 20):s].replace("\n", " ") + "[", match.group(0) + "]")


def clean_organisations(labels, text, drop, added, referenced, template, results, note, places) -> None:
    """ The organisation conventions (conventions.py): no bare `société` or court as legal_structure, courts are
        organisations without `greffe du`, registration offices and the Moniteur are not, names lose outer quotes,
        corporate bodies get their qualifier, bare `siège` only before a place; missing bodies and seats added. """
    for r in labels:
        if id(r) in drop:
            continue
        v, label = r["value"], label_of(r)
        before = v["text"]
        if label == "person" and is_firm(before):
            label = "organization_name"
            r["value"]["labels"] = [label]
            note("firm relabelled from person", label, before, label)
        if label == "organization_name" and (new := org_relabel(label, before)) != label:
            label = new
            r["value"]["labels"] = [label]
            note("body / legal form relabelled from organization_name", label, before, label)
        if label == "organization_name" and before.strip() in places["city"] | places["country"] \
                and r.get("id") not in referenced:
            drop.add(id(r))
            note("place name as organisation dropped", label, before, "")
            continue
        if label in ("organization_name", "legal_structure") and (NOT_AN_ORG.match(before.strip()) or (
                OFFICE_ABBREVIATION.match(before.strip()) and in_office_bracket(text, v["start"], v["end"]))):
            if r.get("id") not in referenced:
                drop.add(id(r))
                note("not an organisation dropped", label, before, "")
            continue
        if label == "legal_structure" and COURT.search(before):
            label = "organization_name"
            r["value"]["labels"] = [label]
            note("court relabelled", label, before, label)
        elif label in ("legal_structure", "corporate_body") and DETERMINED_SOCIETE.match(before.strip()) \
                and r.get("id") not in referenced:
            drop.add(id(r))
            note("bare société dropped", label, before, "")
            continue
        if label == "organization_name":
            span = clean_org_name(text, v["start"], v["end"])
            if span is None:
                if r.get("id") not in referenced:
                    drop.add(id(r))
                    note("not a name dropped", label, before, "")
            elif span != (v["start"], v["end"]):
                set_span(r, text, *span)
                note("name quotes / greffe / court town / punctuation", label, before, r["value"]["text"])
        elif label == "corporate_body":
            end = body_end(text, v["end"])
            if end > v["end"]:
                set_span(r, text, v["start"], end)
                note("body qualifier", label, before, r["value"]["text"])
        elif label == "office_type" and re.fullmatch(r"si[èe]ges?", before.strip(), re.IGNORECASE) \
                and not seat_with_place(text, v["end"]) and r.get("id") not in referenced:
            drop.add(id(r))
            note("bare siège without a place dropped", label, before, "")

    spans = [(r["value"]["start"], r["value"]["end"]) for r in labels if id(r) not in drop]
    spans += [(a["value"]["start"], a["value"]["end"]) for a in added]
    spans += [(r["value"]["start"], r["value"]["end"]) for r in results
              if r.get("type") == "labels" and not consistent(r, text)]
    places_inside = [(r["value"]["start"], r["value"]["end"]) for r in labels
                     if id(r) not in drop and label_of(r) in ("city", "country")]
    spans = [x for x in spans if x not in places_inside]  # a court may contain its town (nested)
    for label, pattern in (("corporate_body", BODY_WORD), ("office_type", OFFICE_WORD),
                           ("organization_name", COURT_NAME), ("organization_name", DUTCH_COURT)):
        for match in pattern.finditer(text):
            s, e = match.span()
            if label == "corporate_body":
                e = body_end(text, e)
            elif re.fullmatch(r"si[èe]ges?", match.group(0), re.IGNORECASE) and not seat_with_place(text, e):
                continue
            if any(a < e and s < b for a, b in spans) or (
                    label != "organization_name" and any(a < e and s < b for a, b in places_inside)):
                continue
            if any(a < e and s < b and not (s <= a and b <= e) for a, b in places_inside):
                continue
            added.append(new_result(template, text, s, e, label))
            spans.append((s, e))
            note("added", label, text[max(0, s - 20):s].replace("\n", " ") + "[", text[s:e] + "]")


def clean_legal(labels, text, drop, added, referenced, template, results, note) -> None:
    """ The legal conventions (conventions.py): legal_act only nouns for acts (no determiner, no framing words);
        archive_reference the whole stamp reference, missing stamps added; deed_number with its marker, never inside
        an archive_reference. """
    for r in labels:
        if id(r) in drop:
            continue
        v, label = r["value"], label_of(r)
        before = v["text"]
        if label == "legal_act":
            span = legal_act_span(text, v["start"], v["end"])
            if span is None:
                if r.get("id") not in referenced:
                    drop.add(id(r))
                    note("legal_act not a noun for an act dropped", label, before, "")
            elif span != (v["start"], v["end"]):
                set_span(r, text, *span)
                note("legal_act framing removed", label, before, r["value"]["text"])
        elif label == "archive_reference":
            span = archive_span(text, v["start"], v["end"])
            if span != (v["start"], v["end"]):
                set_span(r, text, *span)
                note("archive_reference completed", label, before, r["value"]["text"])
    archives = [(r["value"]["start"], r["value"]["end"]) for r in labels
                if id(r) not in drop and label_of(r) == "archive_reference"]
    for match in ARCHIVE_REF.finditer(text):
        s, e = match.span()
        if not any(a < e and s < b for a, b in archives):
            others = [r for r in labels if id(r) not in drop and r["value"]["start"] < e and s < r["value"]["end"]]
            if all(label_of(r) == "deed_number" and s <= r["value"]["start"] and r["value"]["end"] <= e for r in others):
                added.append(new_result(template, text, s, e, "archive_reference"))
                archives.append((s, e))
                note("archive_reference added", "archive_reference", text[max(0, s - 20):s].replace("\n", " ") + "[",
                     match.group(0) + "]")
    for r in labels:
        v = r["value"]
        if id(r) in drop or label_of(r) != "deed_number":
            continue
        if (any(a <= v["start"] and v["end"] <= b for a, b in archives) or re.match(
                r"(?i)^['’\s]*(?:articles?|art\.|paragraphe)", v["text"])) and r.get("id") not in referenced:
            drop.add(id(r))
            note("deed_number inside an archive_reference dropped", "deed_number", v["text"], "")
            continue
        span = deed_span(text, v["start"], v["end"])
        if span != (v["start"], v["end"]) and span[1] > span[0]:
            before = v["text"]
            set_span(r, text, *span)
            note("deed_number with its marker", "deed_number", before, r["value"]["text"])


def _live(labels, drop, added, results, text):
    """ (start, end, label) of the spans still there: kept labels, added ones and broken ones. """
    out = [(r["value"]["start"], r["value"]["end"], label_of(r)) for r in labels if id(r) not in drop]
    out += [(x["value"]["start"], x["value"]["end"], label_of(x)) for x in added]
    out += [(r["value"]["start"], r["value"]["end"], "broken") for r in results
            if r.get("type") == "labels" and not consistent(r, text)]
    return out


def clean_dates(labels, text, drop, added, referenced, template, results, note) -> None:
    """ Dates without article and trailing punctuation, no relative dates; time_period only durations (clock times
        and frequencies dropped, dates relabelled); missing durations added. """
    for r in labels:
        if id(r) in drop or label_of(r) not in ("date", "time_period"):
            continue
        v, label, before = r["value"], label_of(r), r["value"]["text"]
        if label == "time_period":
            kind = period_kind(before)
            if kind is None:
                if r.get("id") not in referenced:
                    drop.add(id(r))
                    note("time_period clock time / frequency dropped", label, before, "")
                continue
            if kind == "date":
                label = "date"
                r["value"]["labels"] = [label]
                note("time_period that is a date relabelled", label, before, label)
            else:
                match = re.match(r"(?i)(?:pour|pendant|durant|de|d['’]une\s+durée\s+de)\s+", before)
                start = v["start"] + (match.end() if match and before[match.end():].strip() else 0)
                end = v["end"]
                while end > start and text[end - 1] in " ,;:.\n":
                    end -= 1
                if (start, end) != (v["start"], v["end"]):
                    set_span(r, text, start, end)
                    note("time_period framing removed", label, before, r["value"]["text"])
                continue
        span = date_span(text, v["start"], v["end"])
        if span is None:
            if r.get("id") not in referenced:
                drop.add(id(r))
                note("relative date dropped", "date", before, "")
        elif span != (v["start"], v["end"]):
            set_span(r, text, *span)
            note("date framing / punctuation", "date", before, r["value"]["text"])
    live = _live(labels, drop, added, results, text)
    for match in DURATION.finditer(text):
        s, e = match.span()
        if not any(a < e and s < b for a, b, _ in live) and not CLOCK_TIME.search(text[e:e + 12]) \
                and not re.search(r"(?i)(?:tous|toutes|chaque)\s+(?:les\s+)?$", text[max(0, s - 15):s]):
            added.append(new_result(template, text, s, e, "time_period"))
            live.append((s, e, "time_period"))
            note("duration added", "time_period", text[max(0, s - 20):s].replace("\n", " ") + "[", match.group(0) + "]")


def clean_securities(labels, text, drop, added, referenced, template, results, note) -> None:
    """ The securities conventions (conventions.py): votes, number of shares with their noun, every kind of security
        as share_class, money re-typed by its context (value per share / share capital / amount), kinds of capital. """
    money_types = ("share_nominal_value", "capital_nominal_value", "amount")
    for match in VOTES.finditer(text):  # votes first: `N voix` was often labelled as a sum or a number of shares
        s, e = match.span()
        exact = False
        for r in labels:
            v = r["value"]
            if id(r) in drop or not (v["start"] < e and s < v["end"]):
                continue
            if label_of(r) == "number_of_votes" and (v["start"], v["end"]) == (s, e):
                exact = True
            elif label_of(r) in ("number_of_votes", "number_of_shares", "date", *money_types) \
                    and r.get("id") not in referenced:
                drop.add(id(r))
                note("votes: wrong or partial label dropped", label_of(r), v["text"], "")
        if not exact:
            added.append(new_result(template, text, s, e, "number_of_votes"))
            note("votes", "number_of_votes", text[max(0, s - 15):s] + "[", match.group(0) + "]")
    for r in labels:
        if id(r) in drop:
            continue
        v, label, before = r["value"], label_of(r), r["value"]["text"]
        if label == "number_of_shares":
            if PERCENT.search(before) or PERCENT.match(text[v["end"]:v["end"] + 12].strip()):
                if r.get("id") not in referenced:
                    drop.add(id(r))
                    note("percentage dropped", label, before, "")
                continue
            end = shares_end(text, v["end"])
            while end > v["start"] and text[end - 1] in " ,;:.\n":
                end -= 1
            if end != v["end"]:
                set_span(r, text, v["start"], end)
                note("number_of_shares with its noun", label, before, r["value"]["text"])
        elif label in money_types:
            if PERCENT.search(before):
                if r.get("id") not in referenced:
                    drop.add(id(r))
                    note("percentage dropped", label, before, "")
                continue
            kind = money_kind(text, v["start"], v["end"])
            if label == "capital_nominal_value" and kind != "share_nominal_value":
                kind = label  # a human capital label stands unless the context clearly says `per share`
            if kind != label:
                r["value"]["labels"] = [kind]
                note(f"money {label} -> {kind}", kind, before, kind)
        elif label == "capital_category":
            if NOT_CAPITAL_KIND.search(before):
                r["value"]["labels"] = ["legal_structure"]
                note("capital_category legal form -> legal_structure", "legal_structure", before, "")
            elif SECURITY.fullmatch(before.strip()):
                r["value"]["labels"] = ["share_class"]
                note("capital_category security -> share_class", "share_class", before, "")
    live = _live(labels, drop, added, results, text)
    classes = [m.span() for m in SECURITY.finditer(text) if is_security_mention(text, *m.span())]
    classes += list(bare_parts(text))
    for s, e in classes:  # every kind of security, also nested inside a number of shares
        overlapping = [(a, b, l) for a, b, l in live if a < e and s < b]
        if any(l == "share_class" for _, _, l in overlapping):
            continue
        if all(l in ("number_of_shares", "number_of_votes") and a <= s and e <= b for a, b, l in overlapping):
            added.append(new_result(template, text, s, e, "share_class"))
            live.append((s, e, "share_class"))
            note("share_class added", "share_class", text[max(0, s - 15):s] + "[", text[s:e] + "]")
    for pattern, kind in ((MONEY, None), (CAPITAL_KIND, "capital_category")):
        for match in pattern.finditer(text):
            s, e = match.span()
            if any(a < e and s < b for a, b, _ in live) or (kind is None and PERCENT.search(text[e:e + 10])) or (
                    kind == "capital_category" and not capital_mention(text, s)):
                continue
            label = kind or money_kind(text, s, e)
            added.append(new_result(template, text, s, e, label))
            live.append((s, e, label))
            note(f"{label} added", label, text[max(0, s - 15):s] + "[", match.group(0) + "]")


def to_four_tags(labels, drop, added, referenced, note, text) -> None:
    """ The learned securities tags: quantity, security, amount, capital_category (conventions.TO_FOUR). The money kind
        stays in the result's meta; a security inside a quantity is dropped (the quantity's noun names it). """
    live = [r for r in labels if id(r) not in drop] + added
    for r in live:
        old = label_of(r)
        new = TO_FOUR.get(old)
        if new and new != old:
            r["value"]["labels"] = [new]
            if new == "amount":
                r.setdefault("meta", {})["money_kind"] = old
            note(f"{old} -> {new}", new, "", "")
    for r in live:  # one boundary for amounts and quantities
        v = r["value"]
        if label_of(r) in ("amount", "quantity") and consistent(r, text):
            span = (amount_span if label_of(r) == "amount" else quantity_span)(text, v["start"], v["end"])
            if span != (v["start"], v["end"]) and span[1] > span[0]:
                before = v["text"]
                set_span(r, text, *span)
                note(f"{label_of(r)} boundary", label_of(r), before, r["value"]["text"])
    quantities = [(r["value"]["start"], r["value"]["end"]) for r in live if label_of(r) == "quantity"]
    for r in live:
        v = r["value"]
        if label_of(r) == "security" and r.get("id") not in referenced and any(
                a <= v["start"] and v["end"] <= b for a, b in quantities):
            if r in added:
                added.remove(r)
            else:
                drop.add(id(r))
            note("security inside a quantity dropped", "security", v["text"], "")


def longest_names(task: dict, stats: Counter, examples: dict) -> None:
    """ The full, longest organization_name, after the per-annotation cleanup: a legal form right before a name joins
        it; a name another annotator of the task labelled longer (containing it) takes that span; a name inside a
        longer name of the same annotation is dropped. """
    text = task["data"]["text"]
    done = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    orgs = lambda a: [r for r in a.get("result", []) if r.get("type") == "labels"
                      and label_of(r) == "organization_name" and consistent(r, text)]
    for annotation in done:
        for r in orgs(annotation):
            start = legal_prefix_start(text, r["value"]["start"])
            if start < r["value"]["start"]:
                before = r["value"]["text"]
                set_span(r, text, start, r["value"]["end"])
                stats[("name with its legal form", "organization_name")] += 1
                if len(examples[("name with its legal form", "organization_name")]) < 4:
                    examples[("name with its legal form", "organization_name")].append(f"{before!r} -> {r['value']['text']!r}")
    every = [(r["value"]["start"], r["value"]["end"]) for a in done for r in orgs(a)]
    for annotation in done:
        referenced = {r.get(k) for r in annotation.get("result", []) if r.get("type") == "relation"
                      for k in ("from_id", "to_id")}
        for r in orgs(annotation):
            v = r["value"]
            outer = [(s, e) for s, e in every if s <= v["start"] and v["end"] <= e and e - s > v["end"] - v["start"]]
            if outer:
                s, e = max(outer, key=lambda x: x[1] - x[0])
                before = v["text"]
                set_span(r, text, s, e)
                stats[("longer name of another annotator", "organization_name")] += 1
                if len(examples[("longer name of another annotator", "organization_name")]) < 4:
                    examples[("longer name of another annotator", "organization_name")].append(
                        f"{before!r} -> {r['value']['text']!r}")
        keep = set(longest([(r["value"]["start"], r["value"]["end"]) for r in orgs(annotation)]))
        seen = set()
        kept = []
        for r in annotation.get("result", []):
            if r in orgs(annotation):
                span = (r["value"]["start"], r["value"]["end"])
                if (span not in keep or span in seen) and r.get("id") not in referenced:
                    stats[("name inside a longer one dropped", "organization_name")] += 1
                    continue
                seen.add(span)
            kept.append(r)
        annotation["result"] = kept
        if "result_count" in annotation:
            annotation["result_count"] = len(kept)


def reanchor(tasks: list[dict], stats: Counter) -> None:
    """ Spans whose offsets and text disagree: moved to where their text is, within 60 characters; dropped if it is
        not there (unless a relation points at them). """
    for task in tasks:
        text = task["data"]["text"]
        for annotation in task.get("annotations", []):
            referenced = {r.get(k) for r in annotation.get("result", []) if r.get("type") == "relation"
                          for k in ("from_id", "to_id")}
            kept = []
            for r in annotation.get("result", []):
                if r.get("type") == "labels" and not consistent(r, text):
                    value = r["value"].get("text", "").replace("\\n", "\n").strip()
                    lo = max(0, r["value"]["start"] - 60)
                    at = text.find(value, lo, min(len(text), r["value"]["end"] + 60 + len(value))) if value else -1
                    if at >= 0:
                        set_span(r, text, at, at + len(value))
                        stats[("broken span re-anchored", label_of(r))] += 1
                    elif r.get("id") not in referenced:
                        stats[("broken span dropped", label_of(r))] += 1
                        continue
                kept.append(r)
            annotation["result"] = kept


TITLE_BEFORE = re.compile(r"(?:^|(?<=[\s(,;:]))((?:m|mm|mme|mlle|me|dr|mr|mrs|messieurs|monsieur|madame|mademoiselle)\.?)"
                          r"\s+$", re.IGNORECASE)
NO_PROPAGATION = {"legal_act"}  # acts are not added export-wide (`prendre acte`, `statuts` everywhere)
RULE_ONLY = {"amount", "quantity", "number_of_votes", "number_of_shares", "archive_reference", "deed_number",
             "capital_category", "share_nominal_value", "capital_nominal_value", "business_activity"}
DETERMINED_SOCIETE = re.compile(r"^(?:(?:la|le|les|l['’]|cette|ces|ladite|la\s+dite|dite|présente|la\s+présente)\s*)*"
                                r"(?:soci[ée]t[ée]s?|vennootschappen?|maatschappij(?:en)?|company)$", re.IGNORECASE)


def acceptable(label: str, full: str, s: int, e: int) -> bool:
    """ Whether a propagated label passes the conventions of its type. """
    w = full[s:e].strip()
    if label in RULE_ONLY or not w:
        return False
    if label == "security":
        return (bool(SECURITY.fullmatch(w)) or (s, e) in set(bare_parts(full))) and is_security_mention(full, s, e)
    if label == "office_type":  # not a bare `bureau` (the meeting's table: `dépose sur le bureau`)
        return not re.fullmatch(r"bureaux?", w, re.IGNORECASE) and (
            not re.fullmatch(r"si[èe]ges?", w, re.IGNORECASE) or seat_with_place(full, e))
    if label == "legal_structure" and re.search(r"commerciales?$", w, re.IGNORECASE):
        return False  # `la loi sur les sociétés commerciales`: a law, not a legal form
    if label in ("legal_structure", "corporate_body", "organization_name") and DETERMINED_SOCIETE.match(w):
        return False
    if label == "organization_name":
        return clean_org_name(full, s, e) == (s, e)
    if label == "corporate_position":
        return not re.fullmatch(r"comparant(?:s|en)?", w, re.IGNORECASE) and lexicon_type(w) in (None, label)
    if label == "occupation":
        return lexicon_type(w) in (None, label)
    if label == "legal_act":
        return not re.fullmatch(r"actes?", w, re.IGNORECASE) and legal_act_span(full, s, e) == (s, e)
    if label == "honorific_title":
        return bool(TITLE_WORD.match(w))
    return True


def quality_pass(tasks: list[dict], stats: Counter, examples: dict) -> None:
    """ Deterministic additions and fixes after the conventions: a title before a labelled name, names labelled as
        titles, the same string labelled elsewhere in the same text, and strings labelled >= 5x and >= 95% as one
        type in the export (not persons, not legal acts). """
    def note(kind, label, before, after):
        stats[(kind, label)] += 1
        if len(examples[(kind, label)]) < 4:
            examples[(kind, label)].append(f"{before!r} -> {after!r}")

    as_type, total, persons = Counter(), Counter(), set()
    for task in tasks:
        text = task["data"]["text"]
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        for r in (done[-1]["result"] if done else []):
            if r.get("type") == "labels" and consistent(r, text):
                as_type[(r["value"]["text"], label_of(r))] += 1
                total[r["value"]["text"]] += 1
                if label_of(r) == "person":
                    persons.add(r["value"]["text"])
    strong = {(w, l) for (w, l), n in as_type.items() if n >= 5 and n / total[w] >= 0.95 and len(w) >= 4
              and l not in NO_PROPAGATION | {"person"}}
    for task in tasks:
        text = task["data"]["text"]
        for annotation in task.get("annotations", []):
            if annotation.get("was_cancelled"):
                continue
            results = annotation.get("result", [])
            labels = [r for r in results if r.get("type") == "labels" and consistent(r, text)]
            template = labels[0] if labels else None
            drop = set()
            # names labelled as titles; initials labelled as titles merged into the person after them
            for r in labels:
                v = r["value"]
                if label_of(r) != "honorific_title" or TITLE_WORD.match(v["text"].strip()):
                    continue
                after = next((p for p in labels if label_of(p) == "person" and 0 <= p["value"]["start"] - v["end"] <= 1), None)
                if re.fullmatch(r"[A-ZÀ-Ý]\.(?:-[A-ZÀ-Ý]\.)?", v["text"].strip()) and after:
                    set_span(after, text, v["start"], after["value"]["end"])
                    drop.add(id(r))
                    note("initial merged into the person", "person", v["text"], after["value"]["text"])
                elif re.fullmatch(r"[A-ZÀ-Ý][\w'’-]{2,}", v["text"].strip()) and v["text"].strip() in persons:
                    r["value"]["labels"] = ["person"]
                    note("name labelled as title -> person", "person", v["text"], "person")
            live = lambda: [(r["value"]["start"], r["value"]["end"]) for r in labels if id(r) not in drop] + \
                [(r["value"]["start"], r["value"]["end"]) for r in added]
            added = []
            # a title right before a labelled name
            for r in labels:
                if id(r) in drop or label_of(r) != "person":
                    continue
                m = TITLE_BEFORE.search(text[max(0, r["value"]["start"] - 14):r["value"]["start"]])
                if m:
                    s = max(0, r["value"]["start"] - 14) + m.start(1)
                    e = s + len(m.group(1))
                    if not any(a < e and s < b for a, b in live()):
                        added.append(new_result(template, text, s, e, "honorific_title"))
                        note("title before a name added", "honorific_title", "", text[s:e] + " " + r["value"]["text"])
            # the same string elsewhere in the same text, and strong strings of the export
            here = {(r["value"]["text"], label_of(r)) for r in labels if id(r) not in drop and len(r["value"]["text"]) >= 3}
            for (w, l), kind in [(x, "same text") for x in here] + [(x, "export-wide") for x in strong - here]:
                if not w.strip() or l == "business_activity":
                    continue
                for m in re.finditer(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])", text):
                    s, e = m.span()
                    if any(a < e and s < b for a, b in live()) or not acceptable(l, text, s, e):
                        continue
                    added.append(new_result(template, text, s, e, l))
                    note(f"propagated ({kind})", l, text[max(0, s - 20):s].replace("\n", " ") + "[", w + "]")
            annotation["result"] = [r for r in results if id(r) not in drop] + added
            if "result_count" in annotation:
                annotation["result_count"] = len(annotation["result"])


def apply_additions(tasks: list[dict], additions: list[dict], stats: Counter) -> None:
    """ Reviewed additions (gold_suggest suggestions accepted by a human, data/ner/gold/reviewed_additions.json): added to
        every finished annotation of their task that has no span overlapping them. """
    by_task = {t["id"]: t for t in tasks}
    for item in additions:
        task = by_task.get(item["task"])
        if task is None or task["data"]["text"][item["start"]:item["end"]] != item["text"]:
            stats[("reviewed addition not applicable", item["label"])] += 1
            continue
        text = task["data"]["text"]
        for annotation in task.get("annotations", []):
            if annotation.get("was_cancelled"):
                continue
            results, applied, drop = annotation.get("result", []), False, set()
            for r in results:  # the human decision wins where it disagrees with an earlier label
                if r.get("type") != "labels" or not (r["value"]["start"] < item["end"] and item["start"] < r["value"]["end"]):
                    continue
                s, e = r["value"]["start"], r["value"]["end"]
                if (s, e) == (item["start"], item["end"]):
                    if label_of(r) != item["label"]:
                        stats[(f"reviewed relabel {label_of(r)} ->", item["label"])] += 1
                    r["value"]["labels"] = [item["label"]]
                    applied = True
                elif item["start"] <= s and e <= item["end"] or not acceptable(label_of(r), text, s, e):
                    drop.add(id(r))
                    stats[("reviewed: conflicting label dropped", label_of(r))] += 1
            annotation["result"] = results = [r for r in results if id(r) not in drop]
            if not applied:
                template = next((r for r in results if r.get("type") == "labels"), None)
                results.append(new_result(template, text, item["start"], item["end"], item["label"]))
                stats[("reviewed addition", item["label"])] += 1
            if "result_count" in annotation:
                annotation["result_count"] = len(results)


def review(tasks: list[dict]) -> str:
    """ Markdown list of what a human should look at in Label Studio (latest annotation of every task). """
    lines = ["# Spans to review by hand\n", "| task | label | span | context |", "|---|---|---|---|"]
    for task in tasks:
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        if not done:
            continue
        text = task["data"]["text"]
        for r in done[-1]["result"]:
            if r.get("type") != "labels":
                continue
            v, label = r["value"], label_of(r)
            reason = None
            if not consistent(r, text):
                reason = "offsets and text disagree"
            elif label == "honorific_title" and not KNOWN_TITLES.match(v["text"].strip()):
                reason = "combined title" if " " in v["text"].strip() else "not a known title (name or initial?)"
            elif label == "person" and (KNOWN_TITLES.match(v["text"].strip()) or TITLE.match(v["text"])):
                reason = "person span that is or starts with a title"
            elif label in ("city", "country") and not re.match(r"[A-ZÀ-Ý]", v["text"].strip()):
                reason = "place name not starting with a capital"
            elif label in ("city", "country") and re.search(r"\d", v["text"]):
                reason = "place name with a digit (an address?)"

            if reason:
                s, e = v["start"], v["end"]
                context = (text[max(0, s - 30):s] + "[" + text[s:e][:60] + "]" + text[e:e + 30]).replace("\n", " ")
                lines.append(f"| {task['id']} | {label}: {reason} | {v.get('text', '')[:40]!r} | {context.replace('|', '/')} |")
    heads = Counter()
    for task in tasks:
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        for r in (done[-1]["result"] if done else []):
            if r.get("type") == "labels" and label_of(r) == "legal_act" and r["value"].get("text", "").split():
                heads[r["value"]["text"].split()[0].lower()] += 1
    if heads:
        lines += ["\n## legal_act head words left after the cleanup (latest annotations)\n",
                  ", ".join(f"{w} {n}" for w, n in heads.most_common(80))]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the annotation conventions to a Label Studio NER export.")
    parser.add_argument("export", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--review", type=Path, default=None)
    parser.add_argument("--additions", type=Path, default=ADDITIONS,
                        help="Reviewed additions per export file name (from gold_suggest, accepted by a human)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out = args.out or args.export.with_name(args.export.stem + ".clean.json")
    review_path = args.review or DEFAULT_REVIEW_DIR / f"{args.export.stem}_review.md"

    tasks = json.loads(args.export.read_text(encoding="utf-8"))
    places = place_names(tasks)
    print(f"place names used to add unlabelled places: {len(places['city'])} cities, {len(places['country'])} countries")
    stats, examples = Counter(), defaultdict(list)
    reanchor(tasks, stats)
    for task in tasks:
        for annotation in task.get("annotations", []):
            if not annotation.get("was_cancelled"):
                clean_annotation(annotation, task["data"]["text"], stats, examples, places)
        longest_names(task, stats, examples)
    quality_pass(tasks, stats, examples)
    if args.additions.exists():
        additions = json.loads(args.additions.read_text(encoding="utf-8")).get(args.export.name, [])
        apply_additions(tasks, additions, stats)
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(review(tasks), encoding="utf-8")

    print(f"Changes (all annotations), written to {out}")
    for (kind, label), n in sorted(stats.items()):
        ex = "; ".join(examples.get((kind, label), [])[:3])
        print(f"  {kind:<34}{label:<20}{n:>5}   {ex}")
    print(f"Review list: {review_path} ({review(tasks).count(chr(10)) - 3} spans)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
