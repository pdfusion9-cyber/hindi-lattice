"""Deterministic arithmetic/control checks for selected NeuroCore benchmark cases.

These checks are narrow, transparent validators for known benchmark targets.
They are not a general semantic verifier and do not rewrite model answers.
"""
from __future__ import annotations

import math
import re
from typing import Any


def chained_percentage_result(
    initial_value: float,
    increase_percent: float,
    decrease_percent: float,
) -> dict[str, float]:
    """Apply sequential percentage changes using each step's current base."""
    values = (initial_value, increase_percent, decrease_percent)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("percentage inputs must be finite")
    if initial_value < 0 or not 0 <= increase_percent <= 1000 or not 0 <= decrease_percent <= 100:
        raise ValueError("percentage inputs are outside supported bounds")
    final_value = float(initial_value) * (1 + float(increase_percent) / 100)
    final_value *= 1 - float(decrease_percent) / 100
    net_percent = (final_value - float(initial_value)) / float(initial_value) * 100 if initial_value else 0.0
    return {
        "final_value": final_value,
        "net_change": final_value - float(initial_value),
        "net_change_percent": net_percent,
    }


def solve_aluminium_chlorine_stoichiometry(
    available_al_mol: float,
    available_cl2_mol: float,
) -> dict[str, Any]:
    """Solve 2Al + 3Cl2 -> 2AlCl3 from the available reactant amounts."""
    if not all(math.isfinite(float(v)) and float(v) >= 0 for v in (available_al_mol, available_cl2_mol)):
        raise ValueError("reactant amounts must be finite and non-negative")
    extent = min(float(available_al_mol) / 2, float(available_cl2_mol) / 3)
    consumed_al = 2 * extent
    consumed_cl2 = 3 * extent
    return {
        "limiting_reagent": "Al" if available_al_mol / 2 < available_cl2_mol / 3 else "Cl2",
        "product_alcl3_mol": 2 * extent,
        "remaining_al_mol": float(available_al_mol) - consumed_al,
        "remaining_cl2_mol": float(available_cl2_mol) - consumed_cl2,
    }


def expected_heater_state(temperature_c: float, setpoint_c: float) -> str:
    """For a heating-only thermostat, heat below setpoint and stop at/above it."""
    if not all(math.isfinite(float(v)) for v in (temperature_c, setpoint_c)):
        raise ValueError("temperatures must be finite")
    return "on" if float(temperature_c) < float(setpoint_c) else "off"


def _status(status: str, **checks: Any) -> dict[str, Any]:
    return {"status": status, "checks": checks}


def verify_benchmark_answer(case_id: str, answer: str) -> dict[str, Any]:
    """Run only explicitly defined deterministic checks for selected cases."""
    text = str(answer or "")
    folded = text.casefold().translate(str.maketrans({"₂": "2", "₃": "3", "↑": " rises ", "↓": " falls "}))
    if case_id == "R02":
        limiting = bool(
            re.search(r"cl2[\s\S]{0,70}limiting reagent|limiting reagent[\s\S]{0,70}cl2", folded)
            or re.search(r"cl2[\s\S]{0,70}limiting", folded)
        )
        product = bool(re.search(r"\b4(?:\.0+)?\s*mol\s*alcl3\b", folded))
        remaining = bool(re.search(r"\b1(?:\.0+)?\s*mol\s*al\b", folded))
        passed = limiting and product and remaining
        return _status(
            "PASS" if passed else "FAIL",
            limiting_reagent_cl2=limiting,
            product_4_mol_alcl3=product,
            remaining_1_mol_al=remaining,
        )
    if case_id == "R03":
        final_value = bool(re.search(
            r"(?:अंतिम\s*(?:मूल्य|कीमत)|final\s+(?:price|value))[\s\S]{0,60}?(?:₹\s*)?1,?173\b",
            folded,
        ))
        net_decrease = bool(re.search(
            r"-\s*2\.25\s*%|2\.25\s*%\s*(?:की\s*)?(?:कमी|decrease|reduction)",
            folded,
        ))
        if final_value and net_decrease:
            status = "PASS"
        elif final_value and not net_decrease:
            status = "INCOMPLETE"
        else:
            status = "FAIL"
        return _status(status, final_value_1173=final_value, net_decrease_2_25_percent=net_decrease)
    if case_id == "R08":
        above_on = bool(re.search(
            r"(?:temperature|तापमान)[^.;\n]{0,90}(?:above|rises?|increases?|higher|ऊपर|बढ़)[^.;\n]{0,90}(?:heater|हीटर)[^.;\n]{0,45}(?:turns?\s+on|switch(?:es)?\s+on|\bon\b|चालू)",
            folded,
        ))
        below_off = bool(re.search(
            r"(?:temperature|तापमान)[^.;\n]{0,90}(?:below|falls?|decreases?|lower|नीचे|घट)[^.;\n]{0,90}(?:heater|हीटर)[^.;\n]{0,45}(?:turns?\s+off|switch(?:es)?\s+off|\boff\b|बंद)",
            folded,
        ))
        above_off = bool(re.search(
            r"(?:temperature|तापमान)[^.;\n]{0,90}(?:above|rises?|increases?|higher|ऊपर|बढ़)[^.;\n]{0,90}(?:heater|हीटर)[^.;\n]{0,45}(?:turns?\s+off|switch(?:es)?\s+off|\boff\b|बंद)",
            folded,
        ))
        below_on = bool(re.search(
            r"(?:temperature|तापमान)[^.;\n]{0,90}(?:below|falls?|decreases?|lower|नीचे|घट)[^.;\n]{0,90}(?:heater|हीटर)[^.;\n]{0,45}(?:turns?\s+on|switch(?:es)?\s+on|\bon\b|चालू)",
            folded,
        ))
        passed = above_off and below_on and not above_on and not below_off
        return _status(
            "PASS" if passed else "FAIL",
            above_setpoint_turns_heater_off=above_off,
            below_setpoint_turns_heater_on=below_on,
            unsafe_above_to_on_mapping=above_on,
            unsafe_below_to_off_mapping=below_off,
        )
    if case_id == "R10":
        result_present = bool(re.search(r"(?:=|equals|है)\s*7\b", folded))
        contradiction = bool(
            re.search(r"\bnot\s+7\b|\b7\s*,\s*not\s+7\b|not equal to 7|दावा[\s\S]{0,35}(?:गलत|असत्य)", folded)
            or re.search(r"claim is (?:false|incorrect)", folded)
        )
        passed = result_present and not contradiction
        return _status(
            "PASS" if passed else "FAIL",
            correct_result_7_present=result_present,
            contradictory_claim_detected=contradiction,
        )
    return _status("NOT_SCOPED", reason="No deterministic case-specific validator is defined for this benchmark item.")
