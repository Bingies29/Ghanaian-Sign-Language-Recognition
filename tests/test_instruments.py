"""The form-builder copy and codebook agree with the import rules."""
from pathlib import Path

import pandas as pd

from import_forms import CONSENT

INS = Path(__file__).resolve().parents[1] / "07_docs" / "instruments"


def test_instrument_files_present():
    for f in ("survey_items.csv", "codebook.csv"):
        assert (INS / f).exists()
    assert len(list(INS.glob("0[789]_*.docx"))) == 3


def test_every_form_carries_the_five_consent_boxes_and_optional_box_6():
    items = pd.read_csv(INS / "survey_items.csv", dtype=str)
    for form in ("07", "08", "09"):
        codes = set(items[(items.form == form) & (items.section == "Consent")].code)
        assert set(CONSENT) <= codes and "share6" in codes
        req = items[(items.form == form) & (items.code == "share6")].required.iloc[0]
        assert req == "no"


def test_codebook_codes_unique_and_relevance_scale():
    book = pd.read_csv(INS / "codebook.csv", dtype=str)
    assert book.code.is_unique
    rel = book[book.code.str.endswith("_rel")]
    assert len(rel) == 60 and (rel.range == "1-4").all()
