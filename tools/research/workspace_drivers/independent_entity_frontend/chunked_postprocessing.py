"""Same-resolution official CropFormer output algebra with bounded GPU masks.

No model, resize, crop, float32, threshold, score formula or suppression-order
change. Each query's original bilinear/sigmoid/crop average is computed twice:
once for the exact official score-priority pixel owner, once for its final mask
score. Final float32 masks reside on CPU; original model code is never edited.
"""

import torch
from torch.nn import functional as F


def _fused_rows(pred_masks, indices, batched_inputs, image_sizes, crop_regions):
    # pred_masks is the actual official upsampled [Q,views,Hpad,Wpad] tensor.
    selected = pred_masks[indices].permute(1, 0, 2, 3)
    full = None
    fused = valid = None
    for view, (logits, batched_input, image_size) in enumerate(
            zip(selected, batched_inputs, image_sizes)):
        oh, ow = batched_input["height"], batched_input["width"]
        sh, sw = image_size
        probabilities = F.interpolate(logits[..., :sh, :sw][None], size=(oh, ow),
                                      mode="bilinear", align_corners=False)[0].sigmoid()
        if view == 0:
            full = probabilities
            fused = torch.zeros_like(full).float()
            valid = torch.zeros_like(full).float() + 1e-16
        else:
            x0, y0, x1, y1 = crop_regions[view - 1]
            fused[..., y0:y1, x0:x1] += probabilities
            valid[..., y0:y1, x0:x1] += 1
    fused += full
    valid += 1
    return fused / valid


def score_numerical_equivalence(left, right):
    """Declared BEFORE pilot: <=2 float32 ULP and <=1.1920929e-7 absolute."""
    if left.dtype != torch.float32 or right.dtype != torch.float32:
        raise ValueError("Official float32 scores required")
    difference = (left - right).abs()
    upper = torch.full_like(left, float("inf"))
    ulp = torch.maximum((torch.nextafter(left, upper) - left).abs(),
                        (torch.nextafter(right, upper) - right).abs())
    acceptable = ((difference <= 2 * ulp) & (difference <= 1.1920928955078125e-7)).all()
    return dict(passed=bool(acceptable), bitwise_equal=bool(torch.equal(left, right)),
                maximum_absolute_difference=float(difference.max()),
                maximum_ULP_difference=float((difference / ulp).max()),
                declared_maximum_ULP=2, declared_absolute_cap=1.1920928955078125e-7)


def inference_whole_views_chunked(self, pred_cls, pred_masks, pred_cls_2d,
                                  pred_masks_2d, batched_inputs, image_sizes,
                                  crop_regions, *, chunk_size=4):
    from detectron2.structures import Boxes, Instances

    if (chunk_size < 1 or self.sem_seg_head.num_classes != 1
            or pred_masks.dtype != torch.float32 or pred_cls.dtype != torch.float32
            or len(batched_inputs) != pred_masks.shape[1]
            or len(crop_regions) != len(batched_inputs) - 1):
        raise ValueError("Actual official class-agnostic float32 views and positive chunk size required")
    # Preserve the official topk(sorted=False), then sort, including exact ties.
    scores = F.softmax(pred_cls, dim=-1)[:, :-1]
    labels = torch.arange(self.sem_seg_head.num_classes, device=self.device).unsqueeze(0).repeat(
        self.num_queries, 1).flatten(0, 1)
    scores_per_image, topk_indices = scores.flatten(0, 1).topk(self.num_queries, sorted=False)
    labels_per_image = labels[topk_indices]
    topk_indices = torch.div(topk_indices, self.sem_seg_head.num_classes, rounding_mode="trunc")
    sorted_scores, ranks = torch.sort(scores_per_image)
    oh, ow = batched_inputs[0]["height"], batched_inputs[0]["width"]
    owner = torch.zeros((oh, ow), dtype=torch.int, device=pred_masks.device)
    for start in range(0, len(ranks), chunk_size):
        selected_rows = ranks[start:start + chunk_size]
        fused = _fused_rows(pred_masks, topk_indices[selected_rows], batched_inputs,
                            image_sizes, crop_regions)
        for local, row in enumerate(selected_rows):
            owner[fused[local] > .5] = int(row) + 1
        del fused
    descending = ranks.flip(0)
    # CPU placement changes memory location, not any official mask value/dtype.
    new_masks = torch.empty((len(ranks), oh, ow), dtype=torch.float32, device="cpu")
    new_scores = torch.empty(len(ranks), dtype=torch.float32, device="cpu")
    descending_scores = sorted_scores.flip(0)
    for start in range(0, len(descending), chunk_size):
        selected_rows = descending[start:start + chunk_size]
        fused = _fused_rows(pred_masks, topk_indices[selected_rows], batched_inputs,
                            image_sizes, crop_regions)
        masks = torch.stack([(owner == int(row) + 1).float() for row in selected_rows])
        # Preserve the authors' second sigmoid of fused probabilities exactly.
        mask_scores = ((fused.sigmoid().flatten(1) * masks.flatten(1)).sum(1)
                       / (masks.flatten(1).sum(1) + 1e-6))
        stop = start + len(selected_rows)
        new_masks[start:stop] = masks.cpu()
        new_scores[start:stop] = (descending_scores[start:stop] * mask_scores).cpu()
        del fused, masks, mask_scores
    result = Instances((oh, ow))
    result.pred_masks = new_masks
    result.pred_boxes = Boxes(torch.zeros((len(ranks), 4)))
    result.scores = new_scores
    result.pred_classes = labels_per_image.cpu()
    return result


def verify_actual_subset(self, official_method, arguments, *, query_count=4):
    """A real model-intermediate subset must match unmodified official output."""
    from types import SimpleNamespace

    pred_cls, pred_masks, pred_cls_2d, pred_masks_2d, *metadata = arguments
    count = min(query_count, len(pred_cls))
    stub = SimpleNamespace(num_queries=count, sem_seg_head=self.sem_seg_head, device=self.device)
    subset = (pred_cls[:count], pred_masks[:count], pred_cls_2d[:, :count],
              pred_masks_2d[:, :count], *metadata)
    reference = official_method.__func__(stub, *subset).to("cpu")
    candidate = inference_whole_views_chunked(stub, *subset, chunk_size=1)
    differences = {}
    for field in ["pred_masks", "pred_classes"]:
        left, right = getattr(reference, field), getattr(candidate, field)
        differences[field] = bool(torch.equal(left, right) and left.dtype == right.dtype)
    score_check = score_numerical_equivalence(reference.scores, candidate.scores)
    if not all(differences.values()) or not score_check["passed"]:
        raise RuntimeError("Real-intermediate exact official postprocessing comparison failed: " + str(differences))
    return dict(actual_model_intermediate_subset=True, query_count=count,
                exact_masks_classes_and_dtype=True, score_numerical_equivalence=score_check,
                NOT_bitwise_score_equivalence=True, fields=differences,
                no_scene_AP=True)
