"""Step 5 (rules): rule-based grammatical errors, modelled on the starter data's error types.

Each rule takes one parsed Sentence, picks a random place where it applies,
edits it in place. A token edited by one rule is never touched by another, so
errors don't overlap.
"""

import random

from sweden_bert.data.lexicon import Lexicon
from sweden_bert.data.tokens import Sentence, Token


# Use the wrong verb form, as in "har anställde" or "kan går".
def _verb_target(sentence: Sentence, token: Token) -> str | None:
    form = token.feats.get("VerbForm")
    if form == "Fin" and token.feats.get("Mood") == "Ind":
        return {"Pres": "inf", "Past": "sup"}.get(token.feats.get("Tense"))
    if any(c.deprel == "aux" for c in sentence.children(token)):
        return {"Inf": "pres ind", "Sup": "pret ind"}.get(form)
    return None


def verb_form(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = []
    for token in sentence.free_tokens({"VERB", "AUX"}):
        target = _verb_target(sentence, token)
        if target == "inf" and sentence.position(token) == 0:
            continue  # "Passar du ...?" -> "Passa du ..." reads as a valid imperative
        lemgram = lex.lemgram(token.text, "vb", token.lemma) if target else None
        if not lemgram:
            continue
        voice = (
            "s-form"
            if any(m.endswith("s-form") for m in lex.msds(lemgram, token.text))
            else "aktiv"
        )
        forms = [f for f in lex.forms(lemgram, f"{target} {voice}") if f != token.text.lower()]
        if forms:
            candidates.append((token, forms[0]))
    if not candidates:
        return False
    token, form = rng.choice(candidates)
    sentence.replace(token, form)
    return True


# Break adjective agreement, as in "stor sjöar" or "huset är stor".
ADJECTIVE_FORMS = ("pos indef sg u nom", "pos indef sg n nom", "pos indef pl nom")


def adjective_agreement(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = []
    for token in sentence.free_tokens({"ADJ"}):
        predicative = any(c.deprel == "cop" for c in sentence.children(token))
        if token.feats.get("Degree") != "Pos" or not (token.deprel == "amod" or predicative):
            continue
        lemgram = lex.lemgram(token.text, "av", token.lemma)
        if not lemgram:
            continue
        current = lex.msds(lemgram, token.text)
        options = {f for msd in ADJECTIVE_FORMS for f in lex.forms(lemgram, msd)}
        options = sorted(
            f for f in options if not lex.msds(lemgram, f) & current
        )  # skip forms valid here
        if options:
            candidates.append((token, options))
    if not candidates:
        return False
    token, options = rng.choice(candidates)
    sentence.replace(token, rng.choice(options))
    return True


# Move the finite verb after the subject, as in "Igår jag åt".
SUBJECTS = {"nsubj", "nsubj:pass", "expl"}


def v2_violation(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = []
    for root in (t for t in sentence.tokens if t.deprel == "root"):
        finite = sentence.finite_verb(root)
        if not finite or finite.id in sentence.touched:
            continue
        verb_pos = sentence.position(finite)
        subject = next((c for c in sentence.children(root) if c.deprel in SUBJECTS), None)
        if verb_pos == 0 or subject is None:
            continue
        span = sentence.subtree_positions(subject)
        contiguous = span[-1] - span[0] + 1 == len(span)
        if (
            span[0] == verb_pos + 1
            and contiguous
            and all(sentence.tokens[p].upos != "PUNCT" for p in span)
        ):
            candidates.append((finite, span[-1]))
    if not candidates:
        return False
    finite, subject_end = rng.choice(candidates)
    sentence.move(finite, subject_end)  # verb now follows the subject
    return True


# Change the noun’s definiteness, as in "det nya hus" or "ett huset".
DEMONSTRATIVES = {"den", "det", "denna", "detta"}
INDEFINITE_ARTICLES = {"en", "ett"}


def _pick_by_gender(forms: list[str], token: Token) -> str:
    ending = {"Com": "n", "Neut": "t"}.get(token.feats.get("Gender"), "")
    return next((f for f in forms if f.endswith(ending)), forms[0])


def definiteness(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = []
    for token in sentence.free_tokens({"NOUN"}):
        feats = token.feats
        if feats.get("Number") != "Sing" or feats.get("Case") == "Gen":
            continue
        kids = sentence.children(token)
        determiners = {c.text.lower() for c in kids if c.deprel == "det"}
        has_adjective = any(c.deprel == "amod" for c in kids)
        has_possessor = any(c.deprel == "nmod:poss" for c in kids)
        if feats.get("Definite") == "Def" and has_adjective and determiners & DEMONSTRATIVES:
            target = "sg indef nom"
        elif feats.get("Definite") == "Ind" and (
            determiners & INDEFINITE_ARTICLES or has_possessor
        ):
            target = "sg def nom"
        else:
            continue
        lemgram = lex.lemgram(token.text, "nn", token.lemma)
        forms = (
            [f for f in lex.forms(lemgram, target) if f != token.text.lower()] if lemgram else []
        )
        if forms:
            candidates.append((token, _pick_by_gender(forms, token)))
    if not candidates:
        return False
    token, form = rng.choice(candidates)
    sentence.replace(token, form)
    return True


# Change noun gender agreement, as in "en hus" or "min hus".
GENDER_SWAP = {
    "en": "ett", "ett": "en", "den": "det", "det": "den", "denna": "detta", "detta": "denna",
    "min": "mitt", "mitt": "min", "din": "ditt", "ditt": "din", "sin": "sitt", "sitt": "sin",
    "vår": "vårt", "vårt": "vår", "er": "ert", "ert": "er", "ingen": "inget", "inget": "ingen",
    "någon": "något", "något": "någon", "annan": "annat", "annat": "annan",
    "vilken": "vilket", "vilket": "vilken",
}  # fmt: skip


def gender(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = []
    for token in sentence.free_tokens({"DET", "PRON"}):
        head = sentence.by_id(token.head)
        if (
            token.deprel in ("det", "nmod:poss")
            and token.text.lower() in GENDER_SWAP
            and head is not None
            and head.upos == "NOUN"
            and head.feats.get("Number") == "Sing"
        ):
            candidates.append(token)
    if not candidates:
        return False
    token = rng.choice(candidates)
    sentence.replace(token, GENDER_SWAP[token.text.lower()])
    return True


# Move negation to the wrong side of the verb, as in "Jag inte kommer".
NEGATIONS = {"inte", "aldrig", "ej"}
SUBORDINATE = {"advcl", "ccomp", "acl", "acl:relcl", "csubj", "csubj:pass"}


def negation_placement(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = []
    for token in sentence.free_tokens():
        head = sentence.by_id(token.head)
        if token.text.lower() not in NEGATIONS or head is None:
            continue
        finite = sentence.finite_verb(head)
        if finite is None or finite.id in sentence.touched:
            continue
        neg_pos, verb_pos = sentence.position(token), sentence.position(finite)
        subordinate = head.deprel in SUBORDINATE or any(
            c.deprel == "mark" for c in sentence.children(head)
        )
        if (subordinate and neg_pos < verb_pos) or (not subordinate and neg_pos > verb_pos > 0):
            candidates.append((token, finite, verb_pos))
    if not candidates:
        return False
    token, finite, verb_pos = rng.choice(candidates)
    # Inserting at the verb's old index puts the negation after the verb (subordinate
    # clause: negation came first) or before it (main clause: negation came after).
    sentence.move(token, verb_pos)
    sentence.touched.add(finite.id)
    return True


# Split one compound into two words, as in "vinter jacka".
def split_compound(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = []
    for token in sentence.free_tokens({"NOUN"}):
        # a lemma of 7+ letters rules out inflected short nouns ("gränsen" -> "grän sen")
        if len(token.lemma) >= 7 and token.text.isalpha():
            parts = lex.split_compound(token.text)
            if parts:
                candidates.append((token, parts))
    if not candidates:
        return False
    token, (first, second) = rng.choice(candidates)
    sentence.replace(token, f"{first} {second}")
    return True


# Change pronoun case or reflexivity, as in "Jag ringde hon" or "Han tog hans jacka".
CASE_SWAP = {
    "jag": "mig", "mig": "jag", "du": "dig", "dig": "du", "han": "honom", "honom": "han",
    "hon": "henne", "henne": "hon", "vi": "oss", "oss": "vi", "ni": "er", "er": "ni",
    "de": "dem", "dem": "de",
}  # fmt: skip
COMPARATIVE = {"än", "som"}  # "större än jag/mig" accepts both cases
# Non-reflexive replacements for sin/sitt/sina and sig, chosen by the clause subject.
POSSESSIVE_BY_SUBJECT = {"han": "hans", "hon": "hennes", "de": "deras"}
OBJECT_BY_SUBJECT = {"han": "honom", "hon": "henne", "de": "dem"}


def _clause_subject(sentence: Sentence, token: Token) -> Token | None:
    """The subject of the nearest clause above `token` (walks up the dependency tree)."""
    node = sentence.by_id(token.head)
    while node is not None:
        subject = next((c for c in sentence.children(node) if c.deprel in SUBJECTS), None)
        if subject is not None:
            return subject
        node = sentence.by_id(node.head)
    return None


def _non_reflexive(
    sentence: Sentence, token: Token, by_pronoun: dict, rng: random.Random
) -> str | None:
    subject = _clause_subject(sentence, token)
    if subject is None:
        return None
    if subject.upos == "PRON":
        return by_pronoun.get(subject.text.lower())
    if subject.upos in ("NOUN", "PROPN"):
        if subject.feats.get("Number") == "Plur":
            return by_pronoun["de"]
        return rng.choice([by_pronoun["han"], by_pronoun["hon"]])
    return None


def pronoun(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = (
        {}
    )  # kind -> [(token, replacement)]; a kind is drawn first so subject swaps don't dominate
    for token in sentence.free_tokens({"PRON", "DET"}):
        text, feats, new, kind = token.text.lower(), token.feats, None, None
        if token.upos == "DET":  # "de flesta" -> "dem flesta"
            if text == "de" and token.deprel == "det":
                new, kind = "dem", "case"
        elif feats.get("Poss") == "Yes":
            if token.lemma == "sig":  # sin/sitt/sina -> hans/hennes/deras
                new, kind = _non_reflexive(sentence, token, POSSESSIVE_BY_SUBJECT, rng), "reflexive"
        elif text == "sig":  # "tog med sig" -> "tog med henne"
            new, kind = _non_reflexive(sentence, token, OBJECT_BY_SUBJECT, rng), "reflexive"
        elif text in CASE_SWAP and feats.get("Case") in ("Nom", "Acc"):
            if not any(c.text.lower() in COMPARATIVE for c in sentence.children(token)):
                new, kind = CASE_SWAP[text], f"case_{feats['Case']}"
        if new:
            candidates.setdefault(kind, []).append((token, new))
    if not candidates:
        return False
    token, new = rng.choice(candidates[rng.choice(sorted(candidates))])
    sentence.replace(token, new)
    return True


# Replace or drop a required preposition, as in "vänta för" or "ansöka X".
# governor lemma -> (the preposition it takes, wrong substitutes). Only collocations where the
# substitutes are clearly wrong with a nominal object ("vänta till" is left out:
# "vänta till maj").
COLLOCATIONS = {
    "vänta": ("på", ["för"]), "bero": ("på", ["av"]), "lyssna": ("på", ["till"]),
    "tänka": ("på", ["om"]), "tro": ("på", ["i"]), "svara": ("på", ["till"]),
    "fundera": ("på", ["om"]), "bra": ("på", ["i"]), "dålig": ("på", ["i"]),
    "duktig": ("på", ["i"]), "arg": ("på", ["till"]), "tycka": ("om", ["på"]),
    "prata": ("om", ["på"]), "tala": ("om", ["på"]), "berätta": ("om", ["på"]),
    "drömma": ("om", ["på"]), "handla": ("om", ["på"]), "ansöka": ("om", ["för"]),
    "påminna": ("om", ["på"]), "intresserad": ("av", ["i", "för"]), "lida": ("av", ["för"]),
    "bestå": ("av", ["från"]), "rädd": ("för", ["av"]), "tacka": ("för", ["om"]),
    "ansvara": ("för", ["om"]), "orolig": ("för", ["om"]), "intressera": ("för", ["av"]),
    "kär": ("i", ["på"]), "förälskad": ("i", ["på"]), "delta": ("i", ["på"]),
    "gift": ("med", ["till"]), "gifta": ("med", ["till"]), "nöjd": ("med", ["på", "av"]),
    "jämföra": ("med", ["till"]), "stolt": ("över", ["på", "av"]), "leta": ("efter", ["för", "på"]),
    "skratta": ("åt", ["på"]),
}  # fmt: skip
DROPPABLE = {
    "vänta",
    "bero",
    "lyssna",
    "ansöka",
    "leta",
    "drömma",
    "skratta",
}  # "vänta bussen" is wrong
PA_PLACES = {
    "fest",
    "jobb",
    "bio",
    "konsert",
    "semester",
    "restaurang",
}  # "på festen", not "i festen"
ISLANDS = {
    "Island",
    "Gotland",
    "Öland",
    "Åland",
    "Kuba",
    "Cypern",
    "Malta",
    "Kreta",
    "Mallorca",
    "Sicilien",
    "Sri",
    "Lanka",
    "Taiwan",
    "Grönland",
    "Jamaica",
    "Madagaskar",
    "Hawaii",
    "Bali",
    "Rhodos",
    "Irland",
    "Filippinerna",
    "Färöarna",
    "Teneriffa",
    "Gran",
    "Canaria",
    "Orust",
    "Tjörn",
}  # take "på"


def preposition(sentence: Sentence, lex: Lexicon, rng: random.Random) -> bool:
    candidates = {}  # kind -> [(token, replacement or None to delete)]
    for token in sentence.free_tokens({"ADP"}):
        text, head, pos = token.text.lower(), sentence.by_id(token.head), sentence.position(token)
        if head is None:
            continue
        # "vänta på bussen": på --case--> bussen --obl--> vänta;
        # "tycka om": om --compound:prt--> tycka
        governor = head if token.deprel == "compound:prt" else sentence.by_id(head.head)
        governs = (
            token.deprel in ("case", "compound:prt")
            and governor is not None
            and sentence.position(governor)
            < pos  # skip fronted phrases: "På biblioteket kan man lyssna ..."
            and COLLOCATIONS.get(governor.lemma, ("",))[0] == text
        )
        if governs:
            for wrong in COLLOCATIONS[governor.lemma][1]:
                candidates.setdefault("collocation", []).append((token, wrong))
            if (
                token.deprel == "case"
                and governor.lemma in DROPPABLE
                and sentence.position(head) > pos
            ):
                candidates.setdefault("missing", []).append(
                    (token, None)
                )  # "vänta på bussen" -> "vänta bussen"
        elif (
            token.deprel == "case"
            and text == "i"
            and head.upos == "PROPN"
            and head.text not in ISLANDS
        ):
            candidates.setdefault("place", []).append((token, "på"))  # "i Sverige" -> "på Sverige"
        elif token.deprel == "case" and text == "på" and head.lemma in PA_PLACES:
            candidates.setdefault("place", []).append((token, "i"))  # "på festen" -> "i festen"
    if not candidates:
        return False
    token, new = rng.choice(candidates[rng.choice(sorted(candidates))])
    if new is None:
        sentence.delete(token)
    else:
        sentence.replace(token, new)
    return True


CORE_RULES = (
    verb_form,
    adjective_agreement,
    v2_violation,
    definiteness,
    gender,
    negation_placement,
    split_compound,
    pronoun,
    preposition,
)


def corrupt(
    sentences: list[Sentence], n_errors: int, lex: Lexicon, rng: random.Random
) -> list[str]:
    """Try rules in a uniformly shuffled order until enough edits succeed."""
    applied = []
    for rule in rng.sample(CORE_RULES, len(CORE_RULES)):
        if len(applied) >= n_errors:
            break
        for sentence in rng.sample(sentences, len(sentences)):
            if rule(sentence, lex, rng):
                applied.append(rule.__name__)
                break
    return applied
