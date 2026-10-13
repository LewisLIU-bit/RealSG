"""Isolated full-query-shape output-memory candidate; not enabled in service.

Keep the official query/image/channel shapes for interpolation, sigmoid and
numerator reduction. Replace binary float masks by bool, reuse probability
buffers in place, and materialize the final official float32 masks on CPU.
No resolution/crops/weights/threshold/score-bound changes; no model training.
"""

import torch
from torch.nn import functional as F


def inference_whole_views_bool_exact(self, pred_cls, pred_masks, pred_cls_2d,
                                     pred_masks_2d, batched_inputs, image_sizes,
                                     crop_regions):
    from detectron2.structures import Boxes, Instances

    if (self.sem_seg_head.num_classes != 1 or pred_masks.dtype != torch.float32
            or pred_cls.dtype != torch.float32):
        raise ValueError("Actual official one-class float32 outputs required")
    height, width = batched_inputs[0]["height"], batched_inputs[0]["width"]
    if height * width >= 2 ** 24:
        raise ValueError("Exact bool-count to float32 denominator requires fewer than 2^24 pixels")
    scores = F.softmax(pred_cls, dim=-1)[:, :-1]
    labels = torch.arange(self.sem_seg_head.num_classes, device=self.device).unsqueeze(0).repeat(
        self.num_queries, 1).flatten(0, 1)
    scores_per_image, topk_indices = scores.flatten(0, 1).topk(self.num_queries, sorted=False)
    labels_per_image = labels[topk_indices]
    topk_indices = torch.div(topk_indices, self.sem_seg_head.num_classes, rounding_mode="trunc")
    # Preserve the official full-query selected tensor layout/strides.
    selected = pred_masks[topk_indices].permute(1, 0, 2, 3)
    probabilities = []
    for logits, original, resized in zip(selected, batched_inputs, image_sizes):
        oh, ow = original["height"], original["width"]
        sh, sw = resized
        restored = F.interpolate(logits[..., :sh, :sw][None], size=(oh, ow),
                                 mode="bilinear", align_corners=False)
        probabilities.append(restored[0].sigmoid())
    del selected, restored, logits
    full = probabilities[0]
    fused = torch.zeros_like(full).float()
    valid = torch.zeros_like(full).float() + 1e-16
    for region, probability in zip(crop_regions, probabilities[1:]):
        x0, y0, x1, y1 = region
        fused[..., y0:y1, x0:x1] += probability
        valid[..., y0:y1, x0:x1] += 1
    del probability, probabilities
    fused += full
    valid += 1
    del full
    # Same full tensor shape and float32 divide, with an aliased destination.
    fused.div_(valid)
    del valid
    binary = fused > .5
    owner = torch.zeros((height, width), dtype=torch.int, device=pred_masks.device)
    sorted_scores, ranks = torch.sort(scores_per_image)
    ranks = ranks + 1
    for index in ranks:
        owner[binary[index - 1]] = int(index)
    del binary
    descending = ranks.flip(0)
    exclusive = torch.stack([owner == int(index) for index in descending])
    # Preserve the original full-query reordering shape before the second sigmoid.
    reordered = torch.stack([fused[int(index) - 1] for index in descending])
    del fused
    # Original formula applies sigmoid twice: second sigmoid is intentional here.
    reordered.sigmoid_()
    reordered.mul_(exclusive)
    numerators = reordered.flatten(1).sum(1)
    # Every original binary float32 addition/count is exact below 2^24 pixels.
    denominators = exclusive.flatten(1).sum(1).to(torch.float32)
    mask_scores = numerators / (denominators + 1e-6)
    new_scores = torch.stack([sorted_scores[len(ranks) - index - 1] for index in range(len(ranks))])
    result = Instances((height, width))
    result.pred_masks = exclusive.cpu().to(torch.float32)
    result.pred_boxes = Boxes(torch.zeros((len(ranks), 4)))
    result.scores = (new_scores * mask_scores).cpu()
    result.pred_classes = labels_per_image.cpu()
    return result
