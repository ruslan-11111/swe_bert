"""SALDO's Swedish morphology lexicon from Språkbanken."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from xml.etree.ElementTree import Element, iterparse

from sweden_bert.config import RAW_DIR
from sweden_bert.data.download import download_remote_file

SALDO_URL = "https://svn.spraakbanken.gu.se/sb-arkiv/pub/lmf/saldom/saldom.xml"
SALDO_FILENAME = "saldom.xml"


@dataclass(frozen=True)
class SaldoForm:
    text: str
    # SALDO's morphosyntactic description of the form
    msd: str


@dataclass(frozen=True)
class SaldoEntry:
    lemma: str
    # SALDO's identifier for the lemma and its inflection pattern
    lemgram: str
    part_of_speech: str
    paradigm: str
    inherent_features: tuple[str, ...]
    forms: tuple[SaldoForm, ...]


class SaldoLexicon:
    def __init__(self, raw_dir: Path = RAW_DIR) -> None:
        self.path = raw_dir / SALDO_FILENAME

    def download(self) -> None:
        download_remote_file(SALDO_URL, SALDO_FILENAME, self.path.parent)

    def entries(self) -> Iterator[SaldoEntry]:
        """Stream lexical entries from the local SALDO XML file."""
        lexicon = None
        with self.path.open("rb") as source:
            for event, element in iterparse(source, events=("start", "end")):
                if event == "start" and element.tag == "Lexicon":
                    lexicon = element
                elif event == "end" and element.tag == "LexicalEntry":
                    if lexicon is None:
                        raise ValueError("SALDO lexical entry found outside the lexicon")
                    entry = _read_entry(element)
                    lexicon.remove(element)
                    yield entry


def _read_entry(element: Element) -> SaldoEntry:
    lemma = _features(element, "Lemma/FormRepresentation/feat")
    inherent_features = tuple(
        feature.attrib["val"]
        for feature in element.iterfind("Lemma/FormRepresentation/feat[@att='inherent']")
    )
    forms = []
    for word_form in element.iterfind("WordForm"):
        features = _features(word_form, "feat")
        forms.append(SaldoForm(text=features["writtenForm"], msd=features["msd"]))
    return SaldoEntry(
        lemma=lemma["writtenForm"],
        lemgram=lemma["lemgram"],
        part_of_speech=lemma["partOfSpeech"],
        paradigm=lemma["paradigm"],
        inherent_features=inherent_features,
        forms=tuple(forms),
    )


def _features(element: Element, path: str) -> dict[str, str]:
    return {feature.attrib["att"]: feature.attrib["val"] for feature in element.iterfind(path)}
