"""Remove duplicate outfield-player detections before assigning track IDs."""

import numpy as np


MIN_DUPLICATE_IOU = 0.25
MAX_FOOT_X_RATIO = 0.70
MAX_FOOT_Y_RATIO = 0.11
MIN_HEIGHT_RATIO = 0.90


def keep_player_detections(boxes, confidence, is_player):
    """Return indices in detector order, keeping the highest-confidence duplicate."""
    sizes = boxes[:, 2:] - boxes[:, :2]
    players = np.flatnonzero(is_player & (sizes > 0).all(axis=1))
    if len(players) < 2:
        return np.arange(len(boxes))

    xyxy = boxes[players]
    widths, heights = sizes[players].T
    area = widths * heights
    overlap = np.minimum(xyxy[:, None, 2:], xyxy[None, :, 2:]) - np.maximum(
        xyxy[:, None, :2], xyxy[None, :, :2]
    )
    intersection = np.maximum(overlap, 0).prod(axis=2)
    iou = intersection / (area[:, None] + area[None, :] - intersection)

    # Use the lower centre of each box as a foot estimate. Normalize x by
    # box width and y by height so that far-away players use tighter gates.
    foot_x = (xyxy[:, 0] + xyxy[:, 2]) / 2
    foot_y = xyxy[:, 3]
    dx = np.abs(foot_x[:, None] - foot_x)
    dy = np.abs(foot_y[:, None] - foot_y)
    min_width = np.minimum(widths[:, None], widths)
    min_height = np.minimum(heights[:, None], heights)
    max_height = np.maximum(heights[:, None], heights)
    duplicates = (
        (iou >= MIN_DUPLICATE_IOU)
        & (dx <= MAX_FOOT_X_RATIO * min_width)
        & (dy <= MAX_FOOT_Y_RATIO * min_height)
        & (min_height >= MIN_HEIGHT_RATIO * max_height)
    )

    suppressed = np.zeros(len(players), dtype=bool)
    for index in np.argsort(-confidence[players], kind="stable"):
        if not suppressed[index]:
            suppressed |= duplicates[index]
            suppressed[index] = False

    keep = np.ones(len(boxes), dtype=bool)
    keep[players[suppressed]] = False
    return np.flatnonzero(keep)


def filter_duplicate_players(predictor):
    """Ultralytics callback registered before the ByteTrack callback."""
    for index, result in enumerate(predictor.results):
        boxes = result.boxes
        if boxes is None or len(boxes) < 2:
            continue
        player_id = next((key for key, name in result.names.items() if name == "player"), None)
        if player_id is None:
            continue
        data = boxes.data.cpu().numpy()
        keep = keep_player_detections(data[:, :4], data[:, -2], data[:, -1] == player_id)
        if len(keep) < len(boxes):
            indices = keep.tolist()
            filtered = result[indices]
            if getattr(result, "feats", None) is not None:
                filtered.feats = result.feats[indices]
            predictor.results[index] = filtered
