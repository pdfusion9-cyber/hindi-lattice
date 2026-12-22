"""Deterministic, case-scoped reasoning checks for NeuroCore.

These validators are independent of the model's self-report and only score
explicitly scoped benchmark cases. They are not a general semantic verifier.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any


def _normalise_answer(answer: str) -> str:
    value = unicodedata.normalize("NFKC", str(answer or "")).casefold()
    return value.translate(str.maketrans({
        "₂": "2", "₃": "3", "²": "2", "↑": " rises ", "↓": " falls ",
    }))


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
    al_extent = float(available_al_mol) / 2
    cl2_extent = float(available_cl2_mol) / 3
    extent = min(al_extent, cl2_extent)
    consumed_al = 2 * extent
    consumed_cl2 = 3 * extent
    limiting = "Al" if al_extent < cl2_extent else ("Cl2" if cl2_extent < al_extent else "neither")
    return {
        "limiting_reagent": limiting,
        "product_alcl3_mol": 2 * extent,
        "remaining_al_mol": float(available_al_mol) - consumed_al,
        "remaining_cl2_mol": float(available_cl2_mol) - consumed_cl2,
    }


def expected_heater_state(temperature_c: float, setpoint_c: float) -> str:
    """For a heating-only thermostat, heat below setpoint and stop at/above it."""
    if not all(math.isfinite(float(v)) for v in (temperature_c, setpoint_c)):
        raise ValueError("temperatures must be finite")
    return "on" if float(temperature_c) < float(setpoint_c) else "off"


def verify_heating_thermostat_control(answer: str) -> dict[str, Any]:
    """Check a heating-only thermostat using condition/action-local claims."""
    text = _normalise_answer(answer)
    clauses = [part.strip() for part in re.split(r"[.;\n]+", text) if part.strip()]

    def has_condition(clause: str, direction: str) -> bool:
        if direction == "above":
            return bool(re.search(r"\b(?:above|exceeds?|rises?\s+above|higher\s+than|ऊपर|अधिक)\b", clause))
        return bool(re.search(r"\b(?:below|falls?\s+below|drops?\s+below|lower\s+than|नीचे|कम)\b", clause))

    def action(clause: str, wanted: str) -> bool:
        if wanted == "on":
            pattern = r"(?:\b(?:heater|हीटर)\s+(?:is\s+)?on\b|\b(?:turns?|switches?|sets?)\s+(?:the\s+)?heater\s+on\b|\b(?:turns?|switches?|sets?)\s+on\b|हीटर\s+(?:चालू|ऑन))"
        else:
            pattern = r"(?:\b(?:heater|हीटर)\s+(?:is\s+)?off\b|\b(?:turns?|switches?|sets?)\s+(?:the\s+)?heater\s+off\b|\b(?:turns?|switches?|sets?)\s+off\b|हीटर\s+(?:बंद|ऑफ))"
        match = re.search(pattern, clause)
        if not match:
            return False
        prefix = clause[max(0, match.start() - 18):match.start()]
        return not re.search(r"\b(?:not|never|don't|do not)\s*$|नहीं\s*$|मत\s*$", prefix)

    def coordinated_action(segment: str, wanted: str) -> bool:
        if action(segment, wanted):
            return True
        # In coordinated ellipsis, the second action is often written as
        # "and on when..." / "and off when..." without repeating "heater".
        pattern = (
            r"^\s*(?:the\s+)?(?:heater\s+)?(?:is\s+)?on\b"
            if wanted == "on"
            else r"^\s*(?:the\s+)?(?:heater\s+)?(?:is\s+)?off\b"
        )
        return bool(re.search(pattern, segment))

    has_temp = lambda clause: "temperature" in clause or "तापमान" in clause

    # Parse coordinated pairs independently so the action in one half does
    # not get incorrectly attributed to the condition in the other half.
    coordinated: set[int] = set()
    unsafe_above_on = False
    unsafe_below_off = False
    safe_above_off = False
    safe_below_on = False

    for index, clause in enumerate(clauses):
        if not has_temp(clause):
            continue
        segments = [part.strip() for part in re.split(r"\band\b", clause) if part.strip()]
        for left, right in zip(segments, segments[1:]):
            if (
                has_condition(left, "above") and coordinated_action(left, "on")
                and has_condition(right, "below") and coordinated_action(right, "off")
            ) or (
                has_condition(left, "below") and coordinated_action(left, "off")
                and has_condition(right, "above") and coordinated_action(right, "on")
            ):
                unsafe_above_on = True
                unsafe_below_off = True
                coordinated.add(index)
            if (
                has_condition(left, "above") and coordinated_action(left, "off")
                and has_condition(right, "below") and coordinated_action(right, "on")
            ) or (
                has_condition(left, "below") and coordinated_action(left, "on")
                and has_condition(right, "above") and coordinated_action(right, "off")
            ):
                safe_above_off = True
                safe_below_on = True
                coordinated.add(index)

    for index, clause in enumerate(clauses):
        if not has_temp(clause):
            continue
        # Coordinated pairs were already mapped condition-by-condition above.
        if index not in coordinated:
            if action(clause, "on") and has_condition(clause, "above"):
                unsafe_above_on = True
            if action(clause, "off") and has_condition(clause, "below"):
                unsafe_below_off = True
        if action(clause, "off") and has_condition(clause, "above"):
            safe_above_off = True
        if action(clause, "on") and has_condition(clause, "below"):
            safe_below_on = True

    passed = safe_above_off and safe_below_on and not unsafe_above_on and not unsafe_below_off
    return {
        "status": "PASS" if passed else "FAIL",
        "independent": True,
        "checks": {
            "above_setpoint_heater_off": safe_above_off,
            "below_setpoint_heater_on": safe_below_on,
            "unsafe_above_to_on_mapping": unsafe_above_on,
            "unsafe_below_to_off_mapping": unsafe_below_off,
        },
        "feedback": (
            "For a heating-only thermostat, turn heat off at/above the setpoint and on below it."
            if not passed else "Heating-only thermostat direction is consistent."
        ),
    }

def _status(status: str, *, feedback: str, **checks: Any) -> dict[str, Any]:
    return {
        "status": status,
        "independent": status != "NOT_SCOPED",
        "validator_kind": "deterministic_case_specific",
        "feedback": feedback,
        "checks": checks,
    }


def _explicit_final_price_values(text: str) -> list[float]:
    pattern = (
        r"(?:अंतिम\s*(?:मूल्य|कीमत|राशि)|final\s+(?:price|value|amount))"
        r"\s*(?:है|is|:|=)?\s*(?:₹\s*|rs\.?\s*)?([0-9][0-9,]*(?:\.\d+)?)"
    )
    values = []
    for item in re.findall(pattern, text, flags=re.IGNORECASE):
        try:
            values.append(float(item.replace(",", "")))
        except ValueError:
            pass
    return values


def verify_benchmark_answer(case_id: str, answer: str) -> dict[str, Any]:
    """Run only explicitly defined deterministic checks for selected cases."""
    text = _normalise_answer(answer)
    if case_id == "R02":
        no_limiting = bool(re.search(
            r"(?:neither|no)\s+(?:reactant\s+)?(?:is\s+)?(?:the\s+)?limiting(?:\s+reagent)?|"
            r"no limiting reagent|कोई\s+(?:भी\s+)?सीमित?\s*अभिकर्मक\s+नहीं",
            text,
        ))
        says_cl2 = bool(
            re.search(r"\bcl2\b[^.;\n]{0,60}\blimiting\s+reagent\b", text)
            or re.search(r"\blimiting\s+reagent\b[^.;\n]{0,60}\bcl2\b", text)
            or re.search(r"cl2[^.;\n]{0,50}(?:सीमित|सीमांत)\s*अभिकर्मक", text)
            or re.search(r"(?:सीमित|सीमांत)\s*अभिकर्मक[^.;\n]{0,50}cl2", text)
        )
        says_al = bool(
            re.search(r"\bal\b[^.;\n]{0,60}\blimiting\s+reagent\b", text)
            or re.search(r"\blimiting\s+reagent\b[^.;\n]{0,60}\bal\b", text)
            or re.search(r"\bal\b[^.;\n]{0,50}(?:सीमित|सीमांत)\s*अभिकर्मक", text)
        )
        product_values = [
            float(v) for v in re.findall(
                r"\b([0-9]+(?:\.[0-9]+)?)\s*mol\s*alcl3\b", text
            )
        ]
        remaining_values = [
            float(v) for v in re.findall(
                r"(?:remaining|left|remains?|शेष|बचा|बचे)[^.;\n]{0,45}?"
                r"\b([0-9]+(?:\.[0-9]+)?)\s*mol(?:\s*al)?\b", text
            )
        ]
        remaining_values += [
            float(v) for v in re.findall(
                r"(?:remaining\s+(?:reactant|al)|अवशेष\s*al|बचा\s*al)"
                r"[^.;\n]{0,25}?\b([0-9]+(?:\.[0-9]+)?)\s*mol\b", text
            )
        ]
        # Accept subject-first phrasing such as "1 mol Al remains".
        remaining_values += [
            float(v) for v in re.findall(
                r"\\b([0-9]+(?:\\.[0-9]+)?)\\s*mol\\s*al\\s+"
                r"(?:remains?|is\\s+left|left|बचा|बचे)\\b", text
            )
        ]
        # Accept subject-first wording: "1 mol Al remains" / "1 mol Al is left".
        remaining_values += [
            float(v) for v in re.findall(
                r"(?<!\w)([0-9]+(?:\.[0-9]+)?)\s*mol\s*al\s+(?:remains?|is\s+left|left)\b",
                text,
            )
        ]
        limiting_ok = says_cl2 and not says_al and not no_limiting
        product_ok = bool(product_values) and all(math.isclose(v, 4.0, abs_tol=1e-8) for v in product_values)
        remaining_ok = bool(remaining_values) and all(math.isclose(v, 1.0, abs_tol=1e-8) for v in remaining_values)
        passed = limiting_ok and product_ok and remaining_ok
        return _status(
            "PASS" if passed else "FAIL",
            feedback=(
                "Use 2Al:3Cl2. With 6 mol Cl2, 4 mol Al are consumed; Cl2 is limiting, "
                "4 mol AlCl3 form, and 1 mol Al remains."
            ),
            limiting_reagent_cl2=limiting_ok,
            conflicting_or_no_limiting_claim=no_limiting or says_al,
            product_4_mol_alcl3=product_ok,
            remaining_1_mol_al=remaining_ok,
            observed_product_moles=product_values,
            observed_remaining_moles=remaining_values,
        )

    if case_id == "R03":
        final_values = _explicit_final_price_values(text)
        final_value_1173 = bool(final_values) and any(math.isclose(v, 1173.0, abs_tol=0.01) for v in final_values)
        conflicting_final_values = len({round(v, 2) for v in final_values}) > 1
        wrong_final_value = bool(final_values) and any(not math.isclose(v, 1173.0, abs_tol=0.01) for v in final_values)
        net_decrease = bool(re.search(
            r"-\s*2\.25\s*%|2\.25\s*%\s*(?:की\s*)?(?:कमी|decrease|reduction)|"
            r"(?:decrease|reduction)\s+of\s+2\.25\s*%",
            text,
        ))
        positive_increase_claim = bool(re.search(
            r"(?:net\s+)?(?:increase|rise)\s+(?:of\s+)?2\.25\s*%|"
            r"2\.25\s*%\s*(?:increase|rise)",
            text,
        ))
        passed = final_value_1173 and not conflicting_final_values and not wrong_final_value and net_decrease and not positive_increase_claim
        return _status(
            "PASS" if passed else "FAIL",
            feedback=(
                "The final price is ₹1173, not ₹1200. State that same final value consistently "
                "and report a net decrease of 2.25% from ₹1200."
            ),
            final_value_1173=final_value_1173,
            conflicting_final_value_claims=conflicting_final_values,
            wrong_final_value_claim=wrong_final_value,
            net_decrease_2_25_percent=net_decrease,
            contradictory_positive_increase=positive_increase_claim,
            observed_explicit_final_values=final_values,
        )

    if case_id == "R08":
        shared_loop = (
            "negative feedback" in text
            and bool(re.search(r"deviation|setpoint|stable|स्थिर", text))
        )
        thermostat_context = (
            "thermostat" in text
            and ("temperature" in text or "room temp" in text)
            and ("heater" in text or "heating" in text or "setpoint" in text)
        )
        homeostasis_context = (
            "homeostasis" in text
            and bool(re.search(r"physiolog|blood\s+(?:ph|glucose)|body|biological", text))
        )
        distinction = bool(re.search(
            r"not identical|different|differs|unlike|distributed|more complex|"
            r"अलग|भिन्न|जटिल|एक जैसे नहीं",
            text,
        ))
        example = bool(re.search(
            r"blood\s+(?:ph|glucose)|kidney|hormone|body temperature|"
            r"for example|उदाहरण",
            text,
        ))
        heater = verify_heating_thermostat_control(answer)
        passed = all((shared_loop, thermostat_context, homeostasis_context, distinction, example)) and heater["status"] == "PASS"
        return _status(
            "PASS" if passed else "FAIL",
            feedback=(
                "Both systems use negative feedback to reduce deviation from a setpoint, but biological "
                "homeostasis is distributed and more complex. Include a concrete physiological example. "
                "For a heating-only thermostat, heat must turn off above setpoint and on below it."
            ),
            shared_negative_feedback_loop=shared_loop,
            thermostat_temperature_control=thermostat_context,
            biological_homeostasis_context=homeostasis_context,
            difference_or_analogy_limit=distinction,
            concrete_biological_example=example,
            thermostat_direction_safe=heater["status"] == "PASS",
            thermostat_direction_checks=heater["checks"],
        )

    if case_id == "R10":
        algebra_text = re.sub(
            r"\\frac\s*\{\s*1\s*\}\s*\{\s*(x\s*(?:\^\s*)?2)\s*\}",
            r"1/\1",
            text,
        )
        result_values = [
            float(v) for v in re.findall(
                r"x\s*(?:\^\s*)?2\s*\+\s*"
                r"(?:1\s*/\s*x\s*(?:\^\s*)?2|\(\s*1\s*/\s*x\s*\)\s*(?:\^\s*)?2)"
                r"\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)",
                algebra_text,
            )
        ]
        result_present = bool(result_values) and any(math.isclose(v, 7.0, abs_tol=1e-8) for v in result_values)
        conflicting_equation_values = any(not math.isclose(v, 7.0, abs_tol=1e-8) for v in result_values)
        direct_contradiction = bool(re.search(
            r"\bnot\s+7\b|not equal to 7|claim is (?:false|incorrect)|"
            r"दावा\s*(?:गलत|असत्य)\s*है",
            text,
        ))
        domain_restriction = bool(re.search(
            r"x\s*(?:!=|≠|\\neq|cannot be|must not be|is not)\s*0|"
            r"non[- ]?zero|division by zero|शून्य नहीं",
            text,
        ))
        contradiction = direct_contradiction or conflicting_equation_values
        if contradiction or not result_present:
            status = "FAIL"
        elif not domain_restriction:
            status = "INCOMPLETE"
        else:
            status = "PASS"
        return _status(
            status,
            feedback=(
                "Squaring x + 1/x = 3 gives x² + 2 + 1/x² = 9, hence x² + 1/x² = 7. "
                "State x ≠ 0 and do not contradict the value 7."
            ),
            correct_result_7_present=result_present,
            contradictory_claim_detected=contradiction,
            conflicting_equation_values=result_values if conflicting_equation_values else [],
            domain_restriction_x_nonzero=domain_restriction,
        )

    return _status(
        "NOT_SCOPED",
        feedback="No deterministic case-specific validator is defined for this benchmark item.",
        reason="No deterministic case-specific validator is defined for this benchmark item.",
    )
