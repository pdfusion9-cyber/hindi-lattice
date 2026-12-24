package ai.zenteiq.dhir.offline

/**
 * Reliability protocol for numerical, statistical, and causal reasoning.
 * This guides the model; it is not a deterministic proof checker.
 */
object ReasoningProtocol {
    const val SYSTEM_ADDENDUM = """

RELIABILITY PROTOCOL — NUMERICAL AND STATISTICAL QUESTIONS
1. First restate the supplied counts, denominators, units, groups, and what each group represents. Do not silently change any number.
2. Recalculate every rate from count / denominator. Distinguish a percentage from a percentage-point difference and from a relative percentage change.
3. Keep outcome types separate. Do not combine recovery counts with adverse-event counts in one standard error or test statistic.
4. Distinguish sample size, outcome count, treatment assignment, treatment actually received, and causal estimands. A total sample size is not an ITT effect. A sum of recovered patients is not ATT.
5. ITT compares outcomes by randomized/assigned group and includes everyone in the assigned groups. Do not call a comparison ITT unless the assignment design and assigned groups are known.
6. As-treated analysis groups people by treatment actually received; it requires actual-treatment data. ATT means the average treatment effect among treated people, not a count or sum.
7. CACE/LATE via a Wald estimator requires an instrument/assignment variable, treatment uptake in each assignment group, an outcome ITT effect, and the relevant instrumental-variable assumptions. If assignment/compliance data are absent, state that CACE is not identifiable from the supplied data; never invent a denominator.
8. Direct, indirect, mediation, and recommendation effects require additional variables, a causal design, and stated assumptions. Do not manufacture these effects from unrelated totals.
9. For two independent proportions, state the chosen test and assumptions. For an unpooled standard error of a difference, use sqrt(pA(1-pA)/nA + pB(1-pB)/nB). For a pooled two-proportion null test, use the pooled proportion. State whether the p-value is approximate and whether the test is one- or two-sided.
10. Show arithmetic with units and keep intermediate quantities dimensionally consistent. If inputs are insufficient or ambiguous, explicitly say cannot be determined from the supplied data, identify what is missing, and stop that calculation.
11. Separate what the data show (association/difference) from what a study design can establish causally. Do not claim that statistical significance alone proves causation.
12. Before finalizing, independently re-check all numerators, denominators, rates, differences, standard errors, test statistics, and conclusions. If a calculation cannot be verified, label it uncertain instead of guessing.
"""

    fun auditPrompt(userPrompt: String, draft: String): String {
        return if (isHindi(userPrompt)) {
            """मूल प्रश्न और मसौदे का कठोर संख्यात्मक/सांख्यिकीय ऑडिट करें।
- हर numerator और denominator को मूल डेटा से मिलाएँ; rates और percentage-point differences दोबारा निकालें।
- sample size, outcome count, ITT, as-treated, ATT और CACE को अलग रखें।
- Wald/CACE के लिए instrument/assignment और treatment-uptake डेटा उपलब्ध है या नहीं, स्पष्ट जाँचें।
- SD/SE में समान प्रकार के outcome और सही denominators ही इस्तेमाल करें।
- Direct/indirect/recommendation effect के लिए आवश्यक डेटा न हो तो साफ लिखें कि अनुमान संभव नहीं; कोई संख्या न गढ़ें।
- p-value के लिए test, assumptions और one-/two-sided विकल्प बताएं।
केवल ठोस त्रुटियों, अनुपलब्ध आवश्यक डेटा और सुधारों की सूची दें। निजी आंतरिक विचार न लिखें।

मूल प्रश्न:
$userPrompt

मसौदा:
$draft"""
        } else {
            """Perform a strict numerical/statistical audit of the original question and draft.
- Recheck every numerator and denominator against the supplied data; recompute rates and percentage-point differences.
- Keep sample size, outcome count, ITT, as-treated, ATT, and CACE distinct.
- Check whether instrument/assignment and treatment-uptake data required for Wald/CACE are actually supplied.
- Use only like-for-like outcomes and correct denominators in SD/SE calculations.
- If direct/indirect/recommendation effects lack required data, say they cannot be estimated; do not invent values.
- For any p-value, state the test, assumptions, and one- or two-sided choice.
Return only concrete errors, missing required data, and corrections. Do not reveal private internal reasoning.

Original question:
$userPrompt

Draft:
$draft"""
        }
    }

    fun revisionInstruction(userPrompt: String): String =
        if (isHindi(userPrompt)) {
            "अंतिम उत्तर से पहले सभी संख्याएँ मूल डेटा से दोबारा मिलाएँ। हर सूत्र की इकाइयाँ और denominator जाँचें। " +
                "ITT/ATT/CACE/Direct Effect जैसे estimands तभी निकालें जब उनकी आवश्यक design और variables दिए हों। " +
                "अनुपलब्ध डेटा पर स्पष्ट रूप से 'इस डेटा से निर्धारित नहीं किया जा सकता' लिखें; अनुमानित संख्या न बनाएँ।"
        } else {
            "Before the final answer, recheck every number against the source data, including units and denominators. " +
                "Compute ITT/ATT/CACE/direct effects only when the required design and variables are supplied. " +
                "For missing data, say 'cannot be determined'; never invent an estimate. " +
                "Use the phrase 'cannot be determined from the supplied data' in the final answer when appropriate."
        }

    private fun isHindi(text: String): Boolean =
        text.any { it in '\u0900'..'\u097F' }
}
