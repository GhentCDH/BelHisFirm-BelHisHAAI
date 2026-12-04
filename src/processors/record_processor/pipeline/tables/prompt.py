"""Prompts for structuring a table's OCR text, one per kind of table (see routing.py for how the kind is decided):

    SHAREHOLDER_PROMPT   a shareholder register   -> schema.SHAREHOLDER_REGISTER_SCHEMA
    GENERIC_PROMPT       a financial statement    -> schema.GENERIC_TABLE_SCHEMA
    GRID_PROMPT          any other table (a grid, e.g. a land register) -> schema.GENERIC_TABLE_SCHEMA
    CLASSIFY_PROMPT      which kind a table is, when routing.classify_by_rules can't tell -> schema.TABLE_KIND_SCHEMA

Each structuring prompt only holds the rules for its own kind, plus GENERAL_RULES. Ported from BelHisFirm---
HisTableFinder's transcribe_tables/prompt.py, where one prompt did both (its STEP 1 classification is now
CLASSIFY_PROMPT, its STEP 2 SHAREHOLDER_PROMPT and its STEP 3 GENERIC_PROMPT).
"""

from __future__ import annotations


CLASSIFY_PROMPT = """TABLE CLASSIFICATION

Decide what kind of table the OCR text below is, as "table_kind":

- "shareholder_register": a list of shareholders and the shares they hold. A
  shareholder entry may be a single person, a group of people named together, or
  a company, and may include an address, occupation, or a representative acting
  on the shareholder's behalf.
- "financial_statement": a bilan (Actif/Passif), a profits et pertes account
  (Débit/Crédit, Doit/Avoir), a répartition or a similar statement: line-item
  labels with one or two amount columns. Section headers (e.g. "Envers la
  société :", "Immobilisé :") introduce a group of rows without a value of their
  own. Subtotal rows are ruled off with a single line above the amount; a final
  total row is ruled off with a double line, or introduced by a word like "Total"
  or "Ensemble".
- "other": anything else, e.g. a plain grid with an explicit header row that does
  not list shareholders.

Return only the JSON object.
"""

SHAREHOLDER_PROMPT_BODY = """SHAREHOLDER REGISTER EXTRACTION

The table below is a shareholder register: it lists shareholders and the shares
they hold. Fill in the JSON schema for it.

- Record exactly what is printed.
- Treat the shareholder and representative separately.
- Never infer or derive data or totals yourself.
- Output must strictly follow the JSON schema.

2.1 Table-level fields
-----------------------
- "title": the caption/heading printed directly above the table, if any;
  otherwise null.
- "entries": every shareholder entry, top to bottom, in reading order. Do not
  create an entry for a row that only carries a total or summary of the OTHER
  entries in this table - whether that row comes before them (e.g. "The
  remaining 785.96 shares are subscribed by the following:", introducing the
  list below) or after them (e.g. a closing "Total: ..." line) - see
  "totalen" below for that. See 2.2's "onbekend" type for the DIFFERENT case
  of a row that states its own distinct block of shares, just without a named
  holder.
- "totalen": grand/running totals for the table AS A WHOLE, ONLY when an
  explicit total figure is actually printed, wherever it appears - before all
  entries (introducing them, e.g. "Les sept cent quatre-vingt-cinq actions
  ... restant sont souscrits par :" followed by the list it introduces),
  after all entries (e.g. "Actions de capital, mille quatre-vingt-six.
  1,086" / "Parts de fondateur, trente-cinq. 35" below a closing rule), or
  both - one item per distinct share type totalled, each in the same shape
  as an entry's "type" items (2.4): "type"/"aantal"/"aantal_numeriek"/
  "waarde". Record the printed figure(s) only - NEVER add up the
  entries' own numbers yourself to compute a total that isn't itself
  printed. Empty array if no such total is printed - this will be the
  common case.
- "footnotes": any other extra text printed around the table, if any (other
  than the totals already captured in "totalen"); otherwise null.

2.2 Per-entry fields
---------------------
For each entry, fill in all of the following - the schema requires every one
of them, so use the field's own "nothing printed" value (an empty string or an
empty array, as noted per field) rather than omitting it or inventing content:

- "aandeelhouder": an object with two sub-fields:
    - "type": "persoon" for a single natural person, "groep" for an entry
      naming multiple people who together form one shareholder (e.g. "les
      epoux X", "MM. X et Y") - there need to be two names present for
      "groep" - "bedrijf" for a company/legal entity - "onbekend" for a row
      that states its own distinct block of shares (a real, separate holding,
      just without any individual named for it), e.g. "Cent nonante-cinq
      actions ... qui se les partagent suivant leurs conventions
      particulières" (a block of shares held collectively by unspecified
      parties "under their own private arrangement", not further broken down
      anywhere in this table).
      IMPORTANT - check this BEFORE picking "groep": if the entry contains a
      phrase like "curateur a la faillite [de] X" (bankruptcy trustee/curator)
      or any other wording naming one person as trustee/administrator/
      representative for another named person, this is NOT "groep". Only the
      person under trusteeship (the one named after "faillite [de]") is the
      shareholder - use "persoon" for them, and put the trustee in
      "vertegenwoordiger" instead (see 2.3 for the full pattern and a worked
      example). Reserve "groep" for entries where the named people are
      genuine co-owners with no such trustee/representative relationship
      between them (e.g. spouses, siblings, business partners all holding the
      shares jointly). A shareholder and a representative are NOT a group!
      IMPORTANT - check this BEFORE picking "onbekend": if a row merely
      introduces or sums the OTHER entries in this table (e.g. "The remaining
      785.96 shares are subscribed by the following:" immediately before a
      list of named people whose shares add up to that figure, or a closing
      "Total: ..." line), it is NOT its own entry at all, "onbekend" or
      otherwise - skip it here and capture its figure in "totalen" (2.1)
      instead. Only use "onbekend" when the row's shares are NOT accounted
      for by any other entry in this table.
    - "aandeelhouder": the full name and titles of the person, group, or
      company, exactly as printed. For "onbekend", the descriptive phrase
      identifying the block of shares, exactly as printed (e.g. everything
      before the share count itself).
- "adres": the address exactly as printed, in full; empty string if none is
  printed. Do not split it into parts.
- "beroep": general profession(s)/occupation(s) printed for this entry
  (e.g. "négociant", "administrateur"), exactly as printed - not necessarily
  related to any representative role. Empty array if none.

2.3 Representative(s): "vertegenwoordiger"
--------------------------------------------
This field is REQUIRED - actively check the entry's text for a representative
before defaulting to an empty array. Do not skip this field.

Shareholders (individuals or companies) are sometimes represented by another
person at the meeting. Capturing this correctly matters.

Add one item per person representing this shareholder, in any of these forms:
- "... vertegenwoordigd door ..." / "... represente(e) par ..."
- a trustee or "curateur"
- "bevoegde persoon" / "assiste de ..." / "pour ..." / "voor ..."

A representative is ALWAYS a natural person. If no representative is stated,
leave "vertegenwoordiger" as an empty array.

A common pattern: "[Name A], [profession], curateur a la faillite [de] [Name
B], proprietaire de N actions ... et [Name B], [profession], tous deux a
[place]." Here the bankrupt person named in the "faillite" phrase ([Name B])
is the actual shareholder, not the curator - the curator only administers the
estate. In this pattern:
- "aandeelhouder": {"type": "persoon", "aandeelhouder": [Name B]} - the
  bankrupt individual named after "faillite" or after "et".
- "vertegenwoordiger": one item for [Name A], with "curateur" and their own
  profession (e.g. "avocat") both in "beroep".
- A trailing phrase like "tous deux a [place]" / "tous les deux a [place]"
  gives the address for BOTH people - copy it into "adres" for the
  shareholder entry AND into "adres" for the representative item.
Do not fold the curator's name or profession into the shareholder's own
"aandeelhouder" or "beroep" fields - keep the two people, and their separate
professions, apart.

Each item has:
- "vertegenwoordiger": the representative's full name, exactly as printed.
- "adres": the representative's address exactly as printed, in full, if given;
  empty string if none is printed.
- "beroep": general profession(s)/occupation(s) printed for the representative
  (e.g. "avocat", "curateur"), exactly as printed. Empty array if none.

"Pour ..." / "Voor ..." rows: a row whose text begins with "Pour"/"Voor"
("for") is still its own shareholder - record its "aandeelhouder",
"adres", shares, etc. normally. Do NOT guess at a representative for these
rows and do NOT copy one forward yourself - leave "vertegenwoordiger" as an
empty array for them. The representative (the person named on the most
recently preceding row that did NOT itself start with "Pour"/"Voor") is
resolved automatically downstream from the row's own printed text.

2.4 Share types: "type"
---------------------------------
This field is REQUIRED - populate it whenever any share count is printed for
the entry, even if there is only a single, implicit share type. Only leave it
as an empty array when the entry prints no share count at all (e.g. a
representative-only row, or a person listed with no shares of their own).

One item per distinct share type/class printed for this entry. Each item has:
- "type": the share type/class/denomination as printed (e.g. "actions de
  capital", "gewone aandelen"). Empty string if none is printed.
- "aantal": REQUIRED. The number of shares in the full written form exactly as
  printed, including any fraction wording (e.g. "cent nonante-cinq", or
  "douze et quatre cinquiemes" when a fraction is stated). A fraction can sit
  right after the whole number ("douze et quatre cinquiemes actions") OR be
  separated from it by other words in between ("cent nonante-cinq actions ET
  quatre cinquiemes D'ACTIONS entierement liberees" - the "quatre cinquiemes"
  still belongs to the same "cent nonante-cinq" count, giving "cent
  nonante-cinq et quatre cinquiemes", even though "d'actions entierement
  liberees" sits between them). Read the whole sentence before deciding a
  count is "done" - do not drop a fraction just because other words come
  between it and its whole number.
- "aantal_numeriek": REQUIRED. The same count in numeral form, mirroring the
  source's OWN numeral notation exactly as printed - including any fraction
  shorthand the source itself uses (e.g. "12.4" if that bare decimal-look mark
  is literally what follows the whole number in print, or "195.4" for the
  separated-fraction example above). Do not correct or reinterpret anything
  here - this is the literal digit as printed, even where it looks
  inconsistent with "aantal" (a downstream process re-derives the true value
  from "aantal" when the two disagree).
- "waarde": the value of this share block, if a separate monetary value is
  actually printed (not derived from "aantal"), always as a plain number but
  including the currency if printed. Empty string if no value is printed.

Even when the entry only states one total (e.g. "proprietaire de cent quinze
actions de capital", with no separate breakdown by class), still add ONE
"type" item for it, using the printed label as "type" (e.g. "actions de
capital").

2.5 Votes: "stemmen"
------------------------
This field is REQUIRED - an empty array if no vote count is printed for this
entry. One item per distinct vote-count mention printed for this entry, in
the same shape as 2.4's share items:
- "type": the vote type as printed (e.g. "stem", "voix"). Empty string if
  none is printed.
- "aantal": REQUIRED. The number of votes in the full written form exactly as
  printed, including any fractional wording.
- "aantal_numeriek": REQUIRED. The same count in numeral form, mirroring the
  source's OWN numeral notation exactly as printed - same rule as 2.4's
  "aantal_numeriek": copy literally, do not correct or reinterpret.

"""

GENERIC_PROMPT_BODY = """FINANCIAL STATEMENT AND TABLE EXTRACTION

The table below is not a shareholder register. Most of these tables are financial
statements: a bilan (Actif/Passif), a profits et pertes account (Débit/Crédit,
Doit/Avoir) or a répartition. Fill in the JSON schema for it.

3.1 Table fields
-----------------
- "title": the OUTER heading that names the whole statement, printed directly
  above the table (e.g. "Bilan au 31 décembre 1914", "Profits et pertes");
  otherwise null. "Actif", "Passif", "Débit", "Crédit", "Doit", "Avoir" are NOT
  the title: they are "section" rows (3.2), or "columns" when they head amount
  columns printed side by side.
- "table_type": "financial_statement" for a bilan-style table of labels and
  amount columns, "grid_table" for a plain table with a printed column-header
  row, "other" for anything else.
- "columns": the headings of the AMOUNT columns, left to right, when the table
  prints two or more amount columns side by side, each under its own heading:
  "Actif." | "Passif.", "Débit" | "Crédit", "Soldes débiteurs." | "Soldes
  créditeurs.", "Fr. c." | "Marks pf.". The label column is not one of them,
  and the heading line is not a row. An empty array when there is one amount
  column (the common case): a heading above a single amount column ("Doit.",
  "Actif.") is a "section" row. An amount printed further right than the items
  above it, under a rule, is NOT a second column: it is a subtotal or total in
  the same column (3.2). When every cell of the rows is an amount (the labels
  are not in the table), every column is an amount column: keep all of them,
  and give the rows an empty label.
- "rows": every row, top to bottom, in reading order - do not skip, merge,
  reorder or summarize rows (3.2 - 3.4).
- "footnotes": text printed below the table; otherwise null.

3.2 Row types
--------------
Every row has "row_type", "label", "values" and "parent". In the OCR text a line
"---" is a printed rule (a line across the amount column), it is not a row.

  row_type     what it is                                     values
  ----------   --------------------------------------------   --------
  header       a printed column-header row                     none
  section      a label-only row that opens a top-level part     none
               of the table: "Actif", "Passif", "Débit",
               "Crédit", "Doit", "Avoir", "Envers la société :"
               (printed as a line above its rows; side by side
               as amount headings they are "columns", 3.1)
  subsection   a label-only row that opens a part INSIDE a      none
               section or subsection: "Immobilisé :",
               "Disponible :", "Réalisable :"
  item         a row with a label and its amount(s)             1 or more
  subtotal     the amount of a section or subsection, after a   1 or more
               single rule ("---"), often without a label
  total        the amount of the whole table, after a double    1 or more
               rule or introduced by "Total"/"Ensemble", often
               only a currency ("Fr.") as label

3.3 Hierarchy ("parent")
-------------------------
"parent" is the exact "label" of the section or subsection a row belongs to,
copied verbatim, or "" for none. The rules are strict:

  row_type     parent
  ----------   ---------------------------------------------------------------
  header       always ""
  section      always "" - a section never belongs to another section
  subsection   the section or subsection directly above it that it is part of
               - never ""
  item         the nearest section or subsection above it; "" only when the
               item is printed before the first section
  subtotal     the section or subsection whose amounts it adds up - never ""
  total        always "" - a total never belongs to a section

A new "section" closes every section and subsection before it. A "subsection"
closes the subsections at its own level or deeper.

Every printed amount is exactly ONE row. A subtotal printed on the same line as
the last item it adds up (in the column further right) is still its own
"subtotal" row, right after that item: the item keeps only its own amount. A table (or one part of a statement,
e.g. its Actif or its Débit) ends in one printed final amount, usually between
rules and with "Fr.": that line is the "total" - one row, never also a
"subtotal" before it. A "subtotal" is only a line printed as its own amount in
the middle of the table; never add one that is not printed.

3.4 Amounts and currency
-------------------------
"values" holds the row's amounts, left to right. With "columns", every row
with amounts has exactly ONE value per column, in the order of "columns": the
amount printed in that column, "»" where a "»" is printed there, "" where
nothing is printed there. Never move an amount to another column. Each
amount is {"amount", "currency"}:
- "amount": exactly as printed, with thousands separators, the centime part and
  placeholder marks ("2,232 60", "26,000 »", "»"), without the currency.
- "currency": the currency printed right next to THIS amount ("fr.", "Fr.",
  "frs", "mk", "£"), as printed. It is usually printed before the first item's
  amount and before the total only - all other amounts get "". Never copy it
  to another amount, never infer it.
- The currency is never part of the "label": a total printed as
  "Fr. 3,022 26" has label "" and amount {"amount": "3,022 26", "currency": "Fr."}.

3.5 Examples
-------------
OCR text:
    CRÉDIT.
    Solde à nouveau fr. 631 82
    Loyers 2,232 60
    Intérêts et divers 157 84
    ---
    Fr. 3,022 26
rows:
    {"row_type": "section",  "label": "CRÉDIT.", "values": [], "parent": ""}
    {"row_type": "item",     "label": "Solde à nouveau", "values": [{"amount": "631 82", "currency": "fr."}], "parent": "CRÉDIT."}
    {"row_type": "item",     "label": "Loyers", "values": [{"amount": "2,232 60", "currency": ""}], "parent": "CRÉDIT."}
    {"row_type": "item",     "label": "Intérêts et divers", "values": [{"amount": "157 84", "currency": ""}], "parent": "CRÉDIT."}
    {"row_type": "total",    "label": "", "values": [{"amount": "3,022 26", "currency": "Fr."}], "parent": ""}

OCR text:
    ACTIF.
    Immobilisé :
    Immeubles fr. 55,359 34
    Matériel 75,452 47
    ---
    130,811 81
    Disponible :
    Caisse 32,220 91
    ---
    Fr. 163,032 72
rows:
    {"row_type": "section",    "label": "ACTIF.", "values": [], "parent": ""}
    {"row_type": "subsection", "label": "Immobilisé :", "values": [], "parent": "ACTIF."}
    {"row_type": "item",       "label": "Immeubles", "values": [{"amount": "55,359 34", "currency": "fr."}], "parent": "Immobilisé :"}
    {"row_type": "item",       "label": "Matériel", "values": [{"amount": "75,452 47", "currency": ""}], "parent": "Immobilisé :"}
    {"row_type": "subtotal",   "label": "", "values": [{"amount": "130,811 81", "currency": ""}], "parent": "Immobilisé :"}
    {"row_type": "subsection", "label": "Disponible :", "values": [], "parent": "ACTIF."}
    {"row_type": "item",       "label": "Caisse", "values": [{"amount": "32,220 91", "currency": ""}], "parent": "Disponible :"}
    {"row_type": "total",      "label": "", "values": [{"amount": "163,032 72", "currency": "Fr."}], "parent": ""}

Two amount columns side by side (cells separated by " | "):
    | ACTIF. | PASSIF.
    Argent en caisse. fr. | 121 » | »
    Capital | » | 200,000 »
    ---
    Fr. | 226,350 65 | 226,350 65
"columns": ["ACTIF.", "PASSIF."]
rows:
    {"row_type": "item",  "label": "Argent en caisse.", "values": [{"amount": "121 »", "currency": "fr."}, {"amount": "»", "currency": ""}], "parent": ""}
    {"row_type": "item",  "label": "Capital", "values": [{"amount": "»", "currency": ""}, {"amount": "200,000 »", "currency": ""}], "parent": ""}
    {"row_type": "total", "label": "", "values": [{"amount": "226,350 65", "currency": "Fr."}, {"amount": "226,350 65", "currency": ""}], "parent": ""}

"""

GRID_PROMPT_BODY = """GRID TABLE EXTRACTION

The table below is neither a shareholder register nor a financial statement: it
is a grid of rows with the same columns, e.g. a land register (parcel number,
kind of land, area in hectares/ares/centiares) or another list with a value per
column. Fill in the JSON schema for it.

Table fields
-------------
- "title": a heading printed directly above the table; otherwise null.
- "table_type": "grid_table" (or "other" when there are no columns at all).
- "columns": the printed column headers, left to right, as printed.
- "rows": see below.
- "footnotes": text printed below the table; otherwise null.

Rows
-----
- ONE row per printed line of the table, in reading order. Never split a line
  over several rows, never merge lines, never skip one. The column-header line
  is already in "columns": do not repeat it as a row.
- "row_type": "item" for an ordinary line; "section" for a label-only line that
  groups the lines below it (e.g. the name of a commune); "total" for a printed
  total line. No "subsection", "subtotal" or "header" rows.
- "label": the first cell of the line, as printed (e.g. the parcel number).
- "values": the other cells of the line, left to right, each as
  {"amount": the cell exactly as printed, "currency": a currency printed in that
  cell, else ""}. Keep a cell as it is separated in the text, also when it is
  text (e.g. "Prairie.") or holds two numbers (e.g. "22 59").
- "parent": the label of the section the line falls under, else "".
- A line that is only "---" is a printed rule: not a row. A "---", "-" or "»"
  INSIDE a line is a cell (an empty or ditto value, e.g. "--- Etang. 68 12" has
  no parcel number): keep it as that cell, as printed - it never makes the line
  a "section".

Example
--------
OCR text:
    Numéro de la parcelle.  Nature de la culture.  Superficie.  Hect.  Ares.  M. c.
    108  Prairie.  22 59
    111  Prairie.  1 29 15
"columns": ["Numéro de la parcelle.", "Nature de la culture.", "Superficie.", "Hect.", "Ares.", "M. c."]
rows:
    {"row_type": "item", "label": "108", "values": [{"amount": "Prairie.", "currency": ""}, {"amount": "22 59", "currency": ""}], "parent": ""}
    {"row_type": "item", "label": "111", "values": [{"amount": "Prairie.", "currency": ""}, {"amount": "1 29 15", "currency": ""}], "parent": ""}
"""

GENERAL_RULES = """GENERAL RULES

- Keep original spelling, abbreviations, and punctuation. Do not modernize or
  translate anything.
- Record numbers exactly as printed, including thousands separators
  (commas or periods), decimal/centime parts, and any placeholder mark such as
  "»", "-", or "id." used in place of a repeated or nil value; convert them to
  plain numbers only where the schema calls for a numeric field (e.g.
  "waarde") - "aantal_numeriek" is the one exception, which must always be the
  literal digit as printed, never corrected.
- Ignore leader dots between a label and its value (or between any two
  columns); they are layout, not content. Never copy a run of repeated
  dots/periods into any field - not even a partial or shortened run. If you
  notice yourself about to output several dots in a row, stop and skip
  straight to the next real piece of text instead.
- If a word or figure is illegible or you are guessing at a damaged character,
  keep your best-effort reading in the cell.
- If a field asked for by the schema has no printed source text to fill it
  with (e.g. no address is printed, no representative is stated, no value is
  given), use that field's own "nothing printed" value - an empty string or
  empty array as noted per field, or null only where a field's own
  description says so (e.g. "title"/"footnotes") - rather than guessing or
  inventing content.
- Output must match the given JSON schema exactly.
"""

_SEPARATOR = "\n------------------------------------------------------------------------------\n\n"
SHAREHOLDER_PROMPT = SHAREHOLDER_PROMPT_BODY + _SEPARATOR + GENERAL_RULES
GENERIC_PROMPT = GENERIC_PROMPT_BODY + _SEPARATOR + GENERAL_RULES
GRID_PROMPT = GRID_PROMPT_BODY + _SEPARATOR + GENERAL_RULES

USER_PROMPT = (
    "Structure this table into the JSON schema you were given. "
    "Return only the JSON object, matching every field in the schema."
)

# Used when the model is only structuring an already-OCR'd transcription
# (see vllm_client.structure_transcription) rather than reading the image
# itself - the prompts' rules still apply unchanged (they describe how to
# interpret content, not how to read pixels).
USER_PROMPT_FROM_TEXT = (
    "Structure the following OCR text of a table into the JSON schema "
    "you were given, matching every field. The text below is already "
    "as printed - do not re-read or second-guess it, just structure it. "
    "Return only the JSON object, written compactly on a single line, "
    "without indentation or line breaks.\n\n{text}"
)

# The same, with the table's grid read next to the plain transcription (see pipeline/tables/grid_read.py): the
# fine-tuned GLM-OCR puts values in their rows and columns well, the plain read has the text more exactly. For a
# financial statement this is the fallback, when the grid read lost or misplaced values (merge.py): {problems} says
# what was wrong with it, so the plain read leads
USER_PROMPT_FROM_TEXT_AND_GRID = (
    "Structure the following table into the JSON schema you were given, matching every field. You get two reads "
    "of the same printed table:\n"
    "1. OCR TEXT: the transcription as printed. Take every word and number from it exactly as written - do not "
    "re-read or second-guess it.\n"
    "2. CELLS: the same table read cell by cell, one printed row per line, cells separated by \" | \", empty cells "
    "kept. Use it to tell which values belong to the same row and in which column each value stands (which amount "
    "is a subtotal, which column a count or an amount is in). Where its words or numbers differ from the OCR text, "
    "the OCR text is right.{problems}\n"
    "Return only the JSON object, written compactly on a single line, without indentation or line breaks.\n\n"
    "OCR TEXT:\n{text}\n\nCELLS:\n{grid}"
)
GRID_PROBLEMS_NOTE = (
    " The CELLS read of this table lost or misplaced values ({problems}): take the rows and every value from the "
    "OCR TEXT, the CELLS only show the columns where they agree with it."
)

# A financial statement whose grid read can lead (merge.py): the two reads merged into one table, the grid's rows and
# columns with the plain read's text and printed rules
USER_PROMPT_FROM_CELLS = (
    "Structure the following table into the JSON schema you were given, matching every field. It was read cell by "
    "cell: one printed row per line, cells separated by \" | \", empty cells kept, so every value stands in its own "
    "column - count the cells. A line \"---\" is a printed rule (a line across the amount column), not a row. The "
    "words and numbers are as printed - do not re-read or second-guess them. Keep every amount in its row and in "
    "its column. Return only the JSON object, written compactly on a single line, without indentation or line "
    "breaks.\n\n{cells}"
)

USER_PROMPT_CLASSIFY = "Title printed above the table: {title}\n\nOCR text of the table:\n\n{text}"
