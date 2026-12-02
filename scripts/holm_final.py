"""Final Holm summary over the class family (config.HOLM_FAMILY) from the committed model JSONs.

  python scripts/holm_final.py
Unlike compare_models.py (which refuses JSONs from modified code or other input files), this
records provenance instead of refusing: the F JSONs come from c131300 + the GradScaler fix
(dirty, fix committed as e932332) and are paired with model A rebuilt on the GPU server
(gap 0.105) rather than the committed A (0.110) that E is paired with. A single-baseline
version follows in the server run. Writes results/comparisons_final.json.
"""

import json

from _common import REPO
from configs import config as C
from src import metrics as M
from src.provenance import write_result


def main():
    root = REPO / "results" / "models"
    A = json.loads((root / "A.json").read_text())
    d = {m: json.loads((root / f"{m}.json").read_text()) for m in C.HOLM_FAMILY}
    p = {m: d[m]["paired_vs_A"]["gap_reduction_A_minus_M"]["p_one_sided"] for m in d}
    adj = M.holm(p)
    out = {"family": C.HOLM_FAMILY, "complete": True, "A_committed_gap": A["report"]["tpr_gap_W_minus_B"],
           "models": {}}
    for m, j in d.items():
        pr = j["paired_vs_A"]
        out["models"][m] = {
            "commit": j["git"]["commit"], "dirty": j["git"]["dirty"],
            "baseline": ("A rebuilt in the same run (gap %.3f)" % j["A_rebuilt_gap"]["est"]
                         if "A_rebuilt_gap" in j else "committed A (results/models/A.json)"),
            "gap": j["report"]["tpr_gap_W_minus_B"],
            "gap_reduction": pr["gap_reduction_A_minus_M"],
            "mae_increase": pr["mae_increase_M_minus_A"],
            "p_one_sided": p[m], "p_holm": adj[m]}
    res = write_result(REPO / "results" / "comparisons_final.json", out, C.as_dict(), REPO)
    for m, r in out["models"].items():
        g, red = r["gap"], r["gap_reduction"]
        print(f"{m}: gap {g['est']:.3f}, reduction {red['est']:+.3f} {red['ci']}, "
              f"p {r['p_one_sided']:.3f}, Holm {r['p_holm']:.3f}  [{r['baseline']}]")
    print("->", res)


if __name__ == "__main__":
    main()
