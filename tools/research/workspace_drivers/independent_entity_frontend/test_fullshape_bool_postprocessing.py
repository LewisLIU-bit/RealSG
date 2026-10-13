"""Strict original-method comparison; CPU-only preparation is GPU-independent."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFLIGHT = HERE.parent / "cropformer_preflight"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
args = parser.parse_args()
if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path[:0] = [str(PREFLIGHT / "cropformer_model_source"), str(PREFLIGHT / "compat_cdis_ops")]
import importlib.abc
import torch
from mask2former.cropformer_model import CropFormer
from fullshape_bool_postprocessing import inference_whole_views_bool_exact
from cache_frozen_cropformer import gpu_lock
from entity_cache import file_record


def compare(queries, case):
    device = args.device
    torch.manual_seed(37)
    classes = torch.randn((queries, 2), device=device)
    logits = torch.randn((queries, 5, 8, 10), device=device) * 3
    if case == "ties":
        classes.zero_()
    elif case == "threshold_exactly_half":
        logits.zero_()
    elif case == "empty":
        logits.fill_(-20)
    elif case == "full_overlap_ties":
        classes.zero_(); logits.fill_(20)
    elif case.startswith("boundary_neighbours"):
        epsilon = {"boundary_neighbours": 1e-6, "boundary_neighbours_subULP": 1e-8,
                   "boundary_neighbours_ULP": 1e-7}[case]
        logits.zero_(); logits[:, :, :, :4] = -epsilon; logits[:, :, :, 4:] = epsilon
    stub = SimpleNamespace(num_queries=queries, sem_seg_head=SimpleNamespace(num_classes=1),
                           device=torch.device(device))
    inputs = [dict(height=10, width=12)] + [dict(height=5, width=6) for _ in range(4)]
    arguments = (classes, logits, torch.zeros((5, queries, 2), device=device),
                 torch.zeros((5, queries, 8, 10), device=device), inputs,
                 [(8, 10)] * 5, [(0, 0, 6, 5), (6, 0, 12, 5), (0, 5, 6, 10), (6, 5, 12, 10)])
    expected = CropFormer.inference_whole_views(stub, *arguments).to("cpu")
    actual = inference_whole_views_bool_exact(stub, *arguments)
    fields = {field: bool(torch.equal(getattr(expected, field), getattr(actual, field))
                          and getattr(expected, field).dtype == getattr(actual, field).dtype)
              for field in ["pred_masks", "scores", "pred_classes"]}
    assert all(fields.values()), (device, queries, case, fields,
                                 float((expected.scores - actual.scores).abs().max()))
    return dict(device=device, queries=queries, case=case, exact_fields_and_dtype=fields)


if __name__ == "__main__":
    def execute():
        return [compare(queries, case) for queries in [7, 200] for case in
                ["random", "ties", "threshold_exactly_half", "empty", "full_overlap_ties",
                 "boundary_neighbours", "boundary_neighbours_subULP", "boundary_neighbours_ULP"]]
    if args.device == "cuda":
        with gpu_lock():
            rows = execute()
    else:
        rows = execute()
    receipt = dict(complete=True, device=args.device, cases=len(rows), results=rows,
                   adapter=file_record(HERE / "fullshape_bool_postprocessing.py"),
                   reference=file_record(PREFLIGHT / "cropformer_model_source/mask2former/cropformer_model.py"),
                   source_only_candidate_not_enabled=True, full_model_forward=False,
                   new_API_calls=0, training=False, scene_AP_computed=False)
    (HERE / ("fullshape_bool_" + args.device + "_equivalence.json")).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(complete=True, device=args.device, exact_cases=len(rows)), indent=2))
