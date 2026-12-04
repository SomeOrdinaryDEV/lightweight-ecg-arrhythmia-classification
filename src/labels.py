"""
Label definitions for both tasks. This is the single source of truth: every other
module imports class names and mappings from here.

Why two tasks
-------------
MIT-BIH labels every *beat*; PTB-XL labels every *10-second record*. PTB-XL never
says which beat is the PVC, so a beat classifier cannot be trained or tested on it.
We therefore define:

  Task A  beat-level,   MIT-BIH only       -> comparable with the AAMI literature
  Task B  window-level, MIT-BIH + PTB-XL   -> the cross-dataset experiments

Task A: AAMI EC57 beat classes (MIT-BIH, inter-patient DS1/DS2 split)
-------------------------------------------------------------------
  N  normal / bundle-branch block / escape beats   N L R e j
  S  supraventricular ectopic                       A a J S
  V  ventricular ectopic                            V E
  F  fusion of ventricular and normal               F
  Q  paced / unclassifiable                         / f Q   -> DROPPED (paced
     records are excluded and only a handful of Q beats remain).

Task B: 10 s rhythm windows, shared label space
-----------------------------------------------
  0 SINUS  sinus rhythm with no ectopic beats (any QRS morphology, incl. BBB,
           matching AAMI where L/R beats count as N)
  1 AF     atrial fibrillation or atrial flutter
  2 VE     non-AF rhythm with >= 1 ventricular ectopic beat (PVC)
  3 SVE    non-AF rhythm with >= 1 supraventricular ectopic beat (PAC), no PVC

Priority when several apply: AF > VE > SVE > SINUS (single-label, softmax).
Anything that cannot be mapped consistently in BOTH datasets is EXCLUDED rather
than dumped into an "Other" class, because an "Other" class would mean different
things in each dataset and corrupt the cross-dataset comparison. Excluded:
  - paced rhythms, SVT/PSVT, VT, ventricular flutter, nodal, idioventricular,
    2nd-degree block, pre-excitation (too rare in one or both datasets)
  - ectopy of unknown origin (PTB-XL PRC(S), BIGU, TRIGU, SVARR without PVC/PAC)
  - MIT-BIH windows where the rhythm changes, or containing Q-class beats
  - PTB-XL records with no rhythm statement

Known limitation (say this in the report): MIT-BIH has few AF records. Under the
DS1/DS2 split only 201 and 203 (DS1) carry AF for training, so the
MIT-BIH -> PTB-XL direction is expected to be weak on AF. This is exactly the kind
of cross-dataset gap the project sets out to measure.
"""
from __future__ import annotations

# --------------------------------------------------------------------------
# MIT-BIH record lists
# --------------------------------------------------------------------------
MITBIH_PACED = (102, 104, 107, 217)

# de Chazal et al. 2004 inter-patient split (22 + 22 records, paced excluded)
MITBIH_DS1 = (101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
              124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230)
MITBIH_DS2 = (100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
              212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234)

# Select leads by NAME, never by channel index: record 114 has MLII on channel 1.
MITBIH_LEAD = "MLII"  # PTB-XL equivalent: lead "II"
PTBXL_LEAD = "II"

# --------------------------------------------------------------------------
# Task A: AAMI beat classes
# --------------------------------------------------------------------------
TASK_A_CLASSES = ("N", "S", "V", "F")

AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}


def aami_class(symbol: str) -> str | None:
    """AAMI class letter for a MIT-BIH beat symbol, or None for non-beat
    annotations (+, ~, |, x, [, ], !, ...)."""
    return AAMI_MAP.get(symbol)


def task_a_label(symbol: str) -> int | None:
    """Integer Task A label, or None if the beat is not used (non-beat or Q)."""
    c = aami_class(symbol)
    return TASK_A_CLASSES.index(c) if c in TASK_A_CLASSES else None


# --------------------------------------------------------------------------
# Task B: shared 10 s window classes
# --------------------------------------------------------------------------
TASK_B_CLASSES = ("SINUS", "AF", "VE", "SVE")
SINUS, AF, VE, SVE = range(4)
WINDOW_SECONDS = 10

# MIT-BIH rhythm annotations (aux_note on '+' annotations)
_MIT_AF_RHYTHMS = {"AFIB", "AFL"}
_MIT_SINUS_RHYTHMS = {"N", "SBR"}          # labelled by beats inside the window
_MIT_ECTOPIC_RHYTHMS = {"B", "T", "AB"}     # bigeminy/trigeminy: need ectopic beats


def normalize_mit_rhythm(aux_note: str) -> str:
    """'(AFIB\\x00' -> 'AFIB'."""
    return aux_note.strip().strip("\x00").lstrip("(").strip()


def mitbih_window_label(rhythms: set[str], beat_symbols: list[str]) -> int | None:
    """Label a MIT-BIH 10 s window.

    rhythms: normalized rhythm(s) in effect at any point in the window.
    beat_symbols: MIT-BIH symbols of beats whose R-peak lies in the window.
    Returns a Task B label or None (exclude window).
    """
    if len(rhythms) != 1:  # rhythm changes inside the window
        return None
    (rhythm,) = rhythms

    classes = {aami_class(s) for s in beat_symbols} - {None}
    if "Q" in classes or not classes:
        return None

    if rhythm in _MIT_AF_RHYTHMS:
        return AF
    if rhythm not in _MIT_SINUS_RHYTHMS | _MIT_ECTOPIC_RHYTHMS:
        return None
    # Fusion beats need a ventricular ectopic focus, so they count as VE.
    if classes & {"V", "F"}:
        return VE
    if "S" in classes:
        return SVE
    if rhythm in _MIT_SINUS_RHYTHMS:
        return SINUS
    return None  # bigeminy/trigeminy label without any ectopic beat: inconsistent


# PTB-XL SCP codes (verified against scp_statements.csv, PTB-XL v1.0.3)
_PTB_AF = {"AFIB", "AFLT"}
_PTB_EXCLUDE_RHYTHM = {"PACE", "SVTAC", "PSVT"}
_PTB_SINUS = {"SR", "STACH", "SBRAD", "SARRH"}
_PTB_UNKNOWN_ECTOPY = {"PRC(S)", "BIGU", "TRIGU", "SVARR"}
PTBXL_CODES_USED = (_PTB_AF | _PTB_EXCLUDE_RHYTHM | _PTB_SINUS
                    | _PTB_UNKNOWN_ECTOPY | {"PVC", "PAC"})


def ptbxl_record_label(scp_codes: dict[str, float]) -> int | None:
    """Label a PTB-XL record from its `scp_codes` dict (ptbxl_database.csv,
    parsed with ast.literal_eval).

    Only the presence of a code matters. For rhythm and form statements PTB-XL
    stores likelihood 0, which means "not specified", not "absent".
    """
    codes = set(scp_codes)
    if codes & _PTB_AF:
        return AF
    if codes & _PTB_EXCLUDE_RHYTHM:
        return None
    if "PVC" in codes:
        return VE
    if "PAC" in codes:
        return SVE
    if codes & _PTB_UNKNOWN_ECTOPY:
        return None
    if codes & _PTB_SINUS:
        return SINUS
    return None


def validate_ptbxl_codes(scp_statements_csv: str) -> None:
    """Fail loudly if any code used here is missing from PTB-XL's code list."""
    import csv
    with open(scp_statements_csv, newline="") as f:
        known = {row[""] for row in csv.DictReader(f)}
    missing = PTBXL_CODES_USED - known
    if missing:
        raise ValueError(f"SCP codes not in PTB-XL: {sorted(missing)}")


# --------------------------------------------------------------------------
# Self-test: python -m src.labels [path/to/scp_statements.csv]
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    assert not set(MITBIH_DS1) & set(MITBIH_DS2)
    assert len(MITBIH_DS1) == len(MITBIH_DS2) == 22
    assert not set(MITBIH_PACED) & set(MITBIH_DS1 + MITBIH_DS2)

    assert task_a_label("L") == 0 and task_a_label("a") == 1
    assert task_a_label("E") == 2 and task_a_label("F") == 3
    assert task_a_label("/") is None and task_a_label("+") is None

    w = mitbih_window_label
    assert w({"N"}, ["N"] * 12) == SINUS
    assert w({"N"}, ["R"] * 12) == SINUS            # RBBB is still sinus
    assert w({"N"}, ["N"] * 11 + ["V"]) == VE
    assert w({"N"}, ["N"] * 10 + ["A", "V"]) == VE   # VE beats SVE
    assert w({"N"}, ["N"] * 11 + ["A"]) == SVE
    assert w({"AFIB"}, ["N"] * 14 + ["V"]) == AF     # AF beats VE
    assert w({"N", "AFIB"}, ["N"] * 12) is None      # rhythm change
    assert w({"VT"}, ["V"] * 20) is None
    assert w({"B"}, ["N", "V"] * 6) == VE
    assert w({"N"}, ["N"] * 11 + ["Q"]) is None
    assert normalize_mit_rhythm("(AFIB\x00") == "AFIB"

    p = ptbxl_record_label
    assert p({"NORM": 100.0, "SR": 0.0}) == SINUS
    assert p({"IMI": 50.0, "SR": 0.0}) == SINUS      # morphology ignored
    assert p({"AFIB": 0.0, "PVC": 0.0}) == AF
    assert p({"SR": 0.0, "PVC": 100.0}) == VE
    assert p({"SR": 0.0, "PAC": 100.0}) == SVE
    assert p({"SR": 0.0, "BIGU": 0.0}) is None
    assert p({"PACE": 0.0}) is None
    assert p({"NORM": 100.0}) is None                # no rhythm statement

    if len(sys.argv) > 1:
        validate_ptbxl_codes(sys.argv[1])
        print("PTB-XL codes OK")
    print("labels.py self-test passed")
