import math

from .....misc import dist_utils


def synchronize_image_records(records):
    merged = {}
    for rank_records in dist_utils.all_gather(records):
        for image_id, values in rank_records.items():
            merged.setdefault(image_id, values)
    return merged


def mean_recorded_values(records):
    values = [value for image_values in records.values() for value in image_values]
    return sum(values) / len(values) if values else math.nan
