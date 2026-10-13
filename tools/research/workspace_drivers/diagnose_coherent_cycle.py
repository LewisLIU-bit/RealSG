"""Independent geometry/ranking diagnosis; GT is never supplied to construction."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v20_work"
DATA = Path("/home/lewisliu/datasets/scannet-sg-processed")
OUT = WORK / "coherent_cycle_diagnosis"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def analyze(pred, gt, evaluator):
    identities, counts = np.unique(gt, return_counts=True)
    eligible = identities[(identities >= 3000) & (counts >= 100)]
    keys = list(pred)
    masks = np.asarray([pred[key]["mask"] for key in keys], bool)
    truth = np.asarray([gt == key for key in eligible], bool)
    intersections = (csr_matrix(masks, dtype=np.int64) @ csr_matrix(truth, dtype=np.int64).T).toarray()
    union = masks.sum(1)[:, None] + truth.sum(1)[None] - intersections
    iou = np.divide(intersections, union, out=np.zeros_like(union, float), where=union > 0)
    oracle = {key: dict(mask=pred[key]["mask"], label_id=pred[key]["label_id"],
                       conf=float(iou[row].max()) if len(eligible) else 0.) for row, key in enumerate(keys)}
    metrics = evaluator([oracle], [gt], None, (3,), ("object",), {3: "object"})
    possible = {}
    for threshold in [.25, .50, .75]:
        matches = iou > threshold
        left, right = linear_sum_assignment(matches, maximize=True)
        possible[str(threshold)] = int(matches[left, right].sum())
    return dict(eligible_GT=len(eligible), predictions=len(keys),
        possible_one_to_one_geometry_matches=possible,
        mean_best_GT_IoU=float(iou.max(0).mean()) if len(keys) and len(eligible) else 0.,
        GT_oracle_ordering_AP_diagnostic_only={key: metrics[key] for key in ["all_ap_25%", "all_ap_50%", "all_ap"]},
        oracle_scores_not_usable_by_algorithm=True, GT_used_only_in_independent_diagnosis=True,
        zero_overlap_predictions=int(np.count_nonzero(iou.max(1) == 0)) if len(eligible) else len(keys))


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "geometry_ranking_diagnosis.json").exists():
        raise FileExistsError("Do not repeat an already completed diagnosis")
    scan = load(ROOT / "scan200_work/evaluate_scan200.py", "pinned_causal_scan")
    scan.verify_evaluator()
    rows = []
    registration = json.loads((WORK / "coherent_identity_bundle_closed/cycle_declarations/continuation_seed.json").read_text())
    scope = [row for row in registration["required_contexts"] if row not in [
        dict(dataset=entry["dataset"], scene=entry["scene"]) for entry in registration["unavailable"]]]
    for entry in scope:
        dataset, scene = entry["dataset"], entry["scene"]
        if dataset == "scannet":
            _, original, gt = scan.result_for(scene, DATA / "partaware_v19" / dataset / scene)
            _, candidate, other_gt = scan.result_for(scene, DATA / "research_cycle/coherent_identity_closed" / dataset / scene)
            if not np.array_equal(gt, other_gt):
                raise ValueError("Fixed source and candidate GT domains differ")
            evaluator = scan.scannet_eval
        else:
            sys.path.insert(0, str(ROOT / "esam_hypersim_work"))
            hyp = load(ROOT / "esam_hypersim_work/evaluate.py", "pinned_causal_hypersim")
            with np.load(ROOT / "esam_hypersim_work/observed_domain.npz", allow_pickle=False) as saved:
                xyz = saved["xyz"]
            with np.load(ROOT / "esam_hypersim_work/evaluation_GT.npz", allow_pickle=False) as saved:
                gt = saved["gt"]
            original, _ = hyp.our_prediction(str(DATA / "partaware_v19"), xyz)
            candidate, _ = hyp.our_prediction(str(DATA / "research_cycle/coherent_identity_closed"), xyz)
            evaluator = hyp.scannet_eval
        row = dict(dataset=dataset, scene=scene, v19=analyze(original, gt, evaluator),
                   candidate=analyze(candidate, gt, evaluator), construction_modified=False,
                   evaluator_unchanged=True, GT_not_exported_to_builder=True)
        rows.append(row)
        (OUT / (dataset + "__" + scene + "_diagnosis.json")).write_text(json.dumps(row, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    receipt = dict(complete=True, scenes=rows, independent_diagnosis_only=True,
        no_new_model_or_API=True, no_training=True, oracle_not_reported_as_actual_accuracy=True,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / "geometry_ranking_diagnosis.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
