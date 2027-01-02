"""Limits on measurements before undoing any treatment, as in the survey fit."""

SYSTOLIC = (90, 200)
TOTAL_CHOLESTEROL = (130, 320)
HDL = (20, 100)
NON_HDL = (TOTAL_CHOLESTEROL[0] - HDL[1], TOTAL_CHOLESTEROL[1] - HDL[0])
EGFR = (15, 140)
BP_DRUG_FALL = 15


def bounded(value, limits):
    low, high = limits
    return min(max(value, low), high)
