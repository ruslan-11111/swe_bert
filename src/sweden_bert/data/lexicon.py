"""SALDO morphology lexicon: real inflected forms for nouns, adjectives and verbs.

The XML is streamed through the SALDO reader.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from sweden_bert.data.saldo import SaldoLexicon

POS = ("nn", "av", "vb")
SKIP_MSD = {"c", "ci", "cm", "sms"}  # compound parts, not standalone words
NOUN_WORD_MSD = {"sg indef nom", "sg def nom", "pl indef nom", "pl def nom"}
SUFFIXES = (
    "skap",
    "het",
    "ning",
    "else",
    "dom",
    "inna",
    "ism",
    "ist",
)


@dataclass
class Lexicon:
    paradigms: dict[str, dict[str, list[str]]] = field(
        default_factory=dict
    )  # lemgram -> msd -> forms
    by_form: dict[tuple[str, str], list[str]] = field(
        default_factory=dict
    )  # (form, pos) -> lemgrams
    compound_initial: set[str] = field(
        default_factory=set
    )  # noun forms usable as first compound part
    noun_forms: set[str] = field(default_factory=set)  # standalone noun forms

    def lemgram(self, form: str, pos: str, lemma: str | None = None) -> str | None:
        """Lemgram for a word form; prefers the one whose base form equals the parser's lemma."""
        candidates = self.by_form.get((form.lower(), pos), [])
        if lemma:
            matching = [c for c in candidates if c.split("..")[0] == lemma.lower()]
            candidates = matching or candidates
        return candidates[0] if candidates else None

    def forms(self, lemgram: str, msd: str) -> list[str]:
        return self.paradigms.get(lemgram, {}).get(msd, [])

    def msds(self, lemgram: str, form: str) -> set[str]:
        form = form.lower()
        return {msd for msd, forms in self.paradigms.get(lemgram, {}).items() if form in forms}

    def split_compound(self, word: str, min_tail: int = 4) -> tuple[str, str] | None:
        """Split a compound into (first part, noun), preferring the longest final noun."""
        word = word.lower()
        for k in range(3, len(word) - min_tail + 1):
            head, tail = word[:k], word[k:]
            if (
                head in self.compound_initial
                and tail in self.noun_forms
                and not tail.startswith(SUFFIXES)
            ):
                return head, tail
        return None

    @classmethod
    def from_saldo(cls, saldo: SaldoLexicon) -> "Lexicon":
        """Index the inflections used by the corruption rules in SALDO's order."""
        lexicon = cls(by_form=defaultdict(list))
        for entry in saldo.entries():
            pos = entry.part_of_speech
            if pos not in POS:
                continue
            table = defaultdict(list)
            for word_form in entry.forms:
                form, msd = word_form.text.lower(), word_form.msd
                if msd in SKIP_MSD:
                    if pos == "nn" and msd == "ci" and not form.endswith("-") and len(form) >= 3:
                        lexicon.compound_initial.add(form)
                    continue
                table[msd].append(form)
                lemgrams = lexicon.by_form[form, pos]
                if entry.lemgram not in lemgrams:
                    lemgrams.append(entry.lemgram)
                if pos == "nn" and msd in NOUN_WORD_MSD and len(form) >= 3:
                    lexicon.noun_forms.add(form)
            lexicon.paradigms[entry.lemgram] = dict(table)
        return lexicon
