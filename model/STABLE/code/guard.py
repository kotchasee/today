"""Walls: what may be seen, and the only door to exam/."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
TRAIN, EXAM, BUILD = ROOT / "train", ROOT / "exam", ROOT / "build"

def check_see(see, root=ROOT):
    """Years up to 2019 are free; 2020-2025 need OPEN_2025.txt; 2026 needs GO_EXAM.txt."""
    see = int(see)
    if see > 2026: raise PermissionError("no data beyond the exam year")
    if see == 2026: return check_exam(root) and see
    if see > 2019 and not (Path(root) / "OPEN_2025.txt").exists(): raise PermissionError("2020-2025 is closed: STABLE/OPEN_2025.txt is missing")
    return see

def check_exam(root=ROOT):
    if not (Path(root) / "GO_EXAM.txt").exists(): raise PermissionError("the exam is locked: STABLE/GO_EXAM.txt is missing")
    return True

def data_dir(exam=False):
    """train/ unless the exam has been opened."""
    if not exam: return TRAIN
    check_exam(); return EXAM

def safe(path, exam=False):
    p = Path(path).resolve()
    assert exam or EXAM not in p.parents, f"refusing to open the exam folder: {p}"
    return p

def last_day(see):
    """Last calendar day the machine may use."""
    return pd.Timestamp(2026, 11, 30) if int(see) == 2026 else pd.Timestamp(int(see), 12, 31)
