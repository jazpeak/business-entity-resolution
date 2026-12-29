"""Assemble code/business_entity_resolution/ for the FINAL model only (M015 system + mmBERT trained on the big clean set).
Copies the exact scripts used, renamed to pipeline stages, and rewrites every absolute server path to ER_ROOT-relative paths."""
import os, re, shutil, sys

SRC = "/path/to/Entity"
PKG = sys.argv[1]                                  # .../code/business_entity_resolution
E = f"{SRC}/experiments"
# old absolute prefix -> new path relative to ER_ROOT (longest first)
MAP = [   # trained models first (shipped in models/), then stage work folders (work/<stage>/ keeps the artifacts/ layout)
    ("student_resource/dataset", "data"),
    ("student_resource/utils/validate_submission.py", "src/utils/validate_submission.py"),
    ("experiments/common", "src/common"),
    ("experiments/b001_native_script", "src/common"),
    ("experiments/b005_dense/models/e5b_dev_v1", "models/blocker_e5"),
    ("experiments/m001_pipeline/artifacts/lgbm_m001.txt", "models/m001_lgbm.txt"),
    ("experiments/m002_mdeberta/model_base", "models/base_mdeberta_v3"),
    ("experiments/m004_missing_tag/artifacts/model_A0", "models/ce_tagged"),
    ("experiments/m004_missing_tag/train_score_fp32.py", "src/ce_mdeberta.py"),
    ("experiments/m008_whats_left/artifacts/model_nce", "models/ce_nameonly"),
    ("experiments/m013_big_ce/artifacts/model_big", "models/ce_street"),
    ("experiments/m010_mmbert/train_score.py", "src/ce_mmbert.py"),
    ("experiments/m019_mmbert_more/model", "models/ce_mmbert"),
    ("experiments/m020_mm_more_ens/fusion", "models/fusion"),
    ("submissions/final/output", "output"),
    ("experiments/splits", "work/splits"),
    ("experiments/b005_dense", "work/blocker"),
    ("experiments/m001_pipeline", "work/m001"),
    ("experiments/m002_mdeberta", "work/ce_candidates"),
    ("experiments/m004_missing_tag", "work/ce_tagged"),
    ("experiments/m008_whats_left", "work/shortlist"),
    ("experiments/m013_big_ce", "work/ce_street"),
    ("experiments/m018_bge_more", "work/ce_bigdata"),
    ("experiments/m019_mmbert_more", "work/ce_mmbert"),
    ("experiments/m010_submit", "work/test"),
    ("experiments/m015_submit", "work/test"),
]
HDR = ('import os as _os\nER_ROOT = _os.environ.get("ER_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  '
       '# package root (code/business_entity_resolution)\n')

REL = [('"../m001_pipeline/artifacts/lgbm_m001.txt"', 'f"{ER_ROOT}/models/m001_lgbm.txt"'), ("../m001_pipeline", "../m001"), ("../m002_mdeberta", "../ce_candidates")]
def rewrite_py(text, depth=2):
    for a, b in REL: text = text.replace(a, b)
    for old, new in MAP:
        abs_old = f"{SRC}/{old}"
        # f-strings: f"/home/.../old  -> f"{ER_ROOT}/new
        text = text.replace(f'f"{abs_old}', f'f"{{ER_ROOT}}/{new}').replace(f"f'{abs_old}", f"f'{{ER_ROOT}}/{new}")
        # plain strings: "/home/.../old  -> f"{ER_ROOT}/new   (only safe when the literal has no braces)
        text = re.sub(r'(?<![fA-Za-z])"' + re.escape(abs_old) + r'([^"{}]*)"', lambda m: f'f"{{ER_ROOT}}/{new}{m.group(1)}"', text)
        text = re.sub(r"(?<![fA-Za-z])'" + re.escape(abs_old) + r"([^'{}]*)'", lambda m: f"f'{{ER_ROOT}}/{new}{m.group(1)}'", text)
    text = text.replace(f'"{SRC}/', 'f"{ER_ROOT}/').replace(f"'{SRC}/", "f'{ER_ROOT}/")   # any remaining root-relative literal
    assert "/path/to" not in text, [l for l in text.split("\n") if "/path/to" in l][:3]
    # insert ER_ROOT definition after the module docstring / first line
    lines = text.split("\n")
    i = 0
    if lines and lines[0].startswith('"""'):
        i = next(k for k, l in enumerate(lines) if (k > 0 and '"""' in l) or (k == 0 and l.count('"""') >= 2)) + 1
    hdr = HDR if depth == 2 else HDR.replace("_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))", "_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))")
    return "\n".join(lines[:i] + [hdr] + lines[i:])

FILES = {   # destination (src/...) : source
    "common/erdata.py": f"{E}/common/erdata.py",
    "common/hn2.py": f"{E}/common/hn2.py",
    "common/b001_lib.py": f"{E}/b001_native_script/b001_lib.py",
    "utils/validate_submission.py": f"{SRC}/student_resource/utils/validate_submission.py",
    "s00_make_split.py": f"{E}/splits/make_split.py",
    "s01_train_blocker.py": f"{E}/b005_dense/train_dense.py",
    "s02_embed_train.py": f"{E}/b005_dense/embed_search.py",
    "s03_block_train.py": f"{E}/m001_pipeline/blocking_all.py",
    "s04_m001_features.py": f"{E}/m001_pipeline/features.py",
    "s05_m001_train.py": f"{E}/m001_pipeline/train_decode.py",
    "s06_ce_candidates.py": f"{E}/m002_mdeberta/prepare.py",
    "s07_tag_missing.py": f"{E}/m004_missing_tag/make_tagged.py",
    "ce_mdeberta.py": f"{E}/m004_missing_tag/train_score_fp32.py",
    "ce_mmbert.py": f"{E}/m010_mmbert/train_score.py",
    "s08_shortlist_nameonly_data.py": f"{E}/m008_whats_left/prepare.py",
    "s09_street_ce_data.py": f"{E}/m013_big_ce/prepare.py",
    "s10_bigdata_ce_data.py": f"{E}/m018_bge_more/prepare.py",
    "t01_block_test.py": f"{E}/m001_pipeline/test_blocking.py",
    "t02_m001_score_test.py": f"{E}/m002_mdeberta/prepare_test.py",
    "t03_prep_test.py": f"{E}/m010_submit/prep_test.py",
    "s11_fusion_train.py": f"{E}/m021_final/fusion_final.py",
    "t04_predict.py": f"{E}/m021_final/predict_final.py",
}
os.makedirs(f"{PKG}/src/common", exist_ok=True); os.makedirs(f"{PKG}/src/utils", exist_ok=True)
for dst, src in FILES.items():
    t = open(src).read()
    out = rewrite_py(t, depth=3 if dst.startswith("common/") else 2) if dst.endswith(".py") and dst != "utils/validate_submission.py" else t
    open(f"{PKG}/src/{dst}", "w").write(out)
    print(f"src/{dst:34s} <- {src.replace(SRC + '/', '')}")
