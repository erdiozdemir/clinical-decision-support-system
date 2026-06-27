import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from api.routes.validate import run_validation_checks

patient_id = "P001"
expression = {"TP53": 2.31, "EGFR": 5.64, "BRCA1": 1.22, "KRAS": 3.31, "PIK3CA": 4.12, "MYC": 2.87, "RB1": 1.55, "PTEN": 3.22, "AKT1": 2.78, "CDKN2A": 1.95, "MDM2": 3.41, "HER2": 5.12, "VEGFR": 2.33, "ALK": 1.87, "RET": 2.44, "MET": 3.11, "FGFR1": 1.99, "IDH1": 1.32, "BRAF": 4.21, "NRAS": 2.65}
mutations = {"TP53_mut": 1, "EGFR_mut": 0, "BRCA1_mut": 0, "KRAS_mut": 1, "PIK3CA_mut": 0, "MYC_amp": 0, "RB1_del": 0, "PTEN_del": 0, "AKT1_mut": 1, "CDKN2A_del": 0, "HER2_amp": 0, "BRAF_mut": 1, "NRAS_mut": 0, "ALK_fusion": 0, "RET_fusion": 0}

try:
    res = run_validation_checks(
        patient_id=patient_id,
        expression=expression,
        mutations=mutations,
        cancer_type="LUAD",
        stage="II",
        expression_uploaded=False,
        mutation_uploaded=False,
        db=None
    )
    print("Validation passed:", res["valid"])
    for s in res["steps"]:
        print(f"[{'X' if s['passed'] else ' '}] {s['label']}")
except Exception as e:
    import traceback
    traceback.print_exc()
