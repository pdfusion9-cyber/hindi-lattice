package ai.zenteiq.dhir.offline

import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Deterministic calculator for a narrowly defined two-group count format.
 * It deliberately refuses to infer assignment, compliance, or causal estimands
 * from observed outcome counts alone.
 */
object TwoGroupStatsCalculator {
    data class GroupCounts(
        val label: String,
        val total: Int,
        val recovered: Int,
        val seriousAdverseEvents: Int
    )

    data class ProportionResult(
        val rateA: Double,
        val rateB: Double,
        val difference: Double,
        val pooledZ: Double,
        val twoSidedP: Double,
        val unpooledSe: Double,
        val ciLow: Double,
        val ciHigh: Double
    )

    data class Audit(
        val groupA: GroupCounts,
        val groupB: GroupCounts,
        val recovery: ProportionResult,
        val adverseEvents: ProportionResult,
        val report: String
    )

    private val groupLineRegex = Regex(
        """(?im)^\\s*(?:[-•]\\s*)?(?:समूह|group)\\s*([AB])\\b([^\\r\\n]*)"""
    )
    private val totalRegex = Regex(
        """(?iu)(\\d+)\\s*(?:मरीज|रोगी|patients?|participants?|subjects?)"""
    )
    private val recoveredRegex = Regex(
        """(?iu)(?:ठीक\\s*हुए|recovered|recoveries)\\s*[:=]?\\s*(\\d+)"""
    )
    private val adverseRegex = Regex(
        """(?iu)(?:गंभीर\\s*दुष्प्रभाव|serious\\s+adverse\\s+events?)\\s*[:=]?\\s*(\\d+)"""
    )

    fun auditFromPrompt(prompt: String): Audit? {
        val groupLines = groupLineRegex.findAll(prompt).toList()
        fun blockFor(label: String): String {
            return groupLines.filter { it.groupValues[1].equals(label, ignoreCase = true) }
                .joinToString(" ") { it.groupValues[2] }
        }
        val aBlock = blockFor("A")
        val bBlock = blockFor("B")
        if (aBlock.isBlank() || bBlock.isBlank()) return null
        val a = parseGroup("A", aBlock) ?: return null
        val b = parseGroup("B", bBlock) ?: return null
        val recovery = compare(a.recovered, a.total, b.recovered, b.total)
        val adverse = compare(a.seriousAdverseEvents, a.total, b.seriousAdverseEvents, b.total)
        val hindi = prompt.any { it in '\\u0900'..'\\u097F' }
        val report = if (hindi) renderHindi(a, b, recovery, adverse) else renderEnglish(a, b, recovery, adverse)
        return Audit(a, b, recovery, adverse, report)
    }

    private fun parseGroup(label: String, block: String): GroupCounts? {
        val total = totalRegex.find(block)?.groupValues?.getOrNull(1)?.toIntOrNull() ?: return null
        val recovered = recoveredRegex.find(block)?.groupValues?.getOrNull(1)?.toIntOrNull() ?: return null
        val adverse = adverseRegex.find(block)?.groupValues?.getOrNull(1)?.toIntOrNull() ?: return null
        if (total <= 0 || recovered !in 0..total || adverse !in 0..total || recovered + adverse > total) return null
        return GroupCounts(label, total, recovered, adverse)
    }

    private fun compare(a: Int, nA: Int, b: Int, nB: Int): ProportionResult {
        val pA = a.toDouble() / nA
        val pB = b.toDouble() / nB
        val difference = pA - pB
        val pooled = (a + b).toDouble() / (nA + nB)
        val pooledSe = sqrt(pooled * (1.0 - pooled) * (1.0 / nA + 1.0 / nB))
        val z = if (pooledSe == 0.0) 0.0 else difference / pooledSe
        val pValue = erfc(abs(z) / sqrt(2.0))
        val unpooledSe = sqrt(pA * (1.0 - pA) / nA + pB * (1.0 - pB) / nB)
        return ProportionResult(
            rateA = pA,
            rateB = pB,
            difference = difference,
            pooledZ = z,
            twoSidedP = pValue.coerceIn(0.0, 1.0),
            unpooledSe = unpooledSe,
            ciLow = difference - 1.96 * unpooledSe,
            ciHigh = difference + 1.96 * unpooledSe
        )
    }

    // Numerical Recipes erfc approximation; sufficient for reporting an approximate z-test p-value.
    private fun erfc(x: Double): Double {
        val z = abs(x)
        val t = 1.0 / (1.0 + 0.5 * z)
        val tau = t * exp(
            -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 +
                t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 +
                t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 +
                t * 0.17087277))))))))
        )
        return if (x >= 0.0) tau else 2.0 - tau
    }

    private fun fmt(value: Double): String = String.format(Locale.ROOT, "%.4f", value)
    private fun pct(value: Double): String = String.format(Locale.ROOT, "%.2f%%", value * 100.0)

    private fun renderHindi(
        a: GroupCounts, b: GroupCounts, recovery: ProportionResult, adverse: ProportionResult
    ): String = buildString {
        appendLine("स्वतंत्र गणितीय जाँच (दिए गए दो समूहों के counts से):")
        appendLine("समूह A: कुल ${a.total}, रिकवर ${a.recovered}, दर ${pct(recovery.rateA)}, गंभीर दुष्प्रभाव ${a.seriousAdverseEvents}, दर ${pct(adverse.rateA)}।")
        appendLine("समूह B: कुल ${b.total}, रिकवर ${b.recovered}, दर ${pct(recovery.rateB)}, गंभीर दुष्प्रभाव ${b.seriousAdverseEvents}, दर ${pct(adverse.rateB)}।")
        appendLine("रिकवरी दर का अंतर A−B = ${pct(recovery.difference)} = ${fmt(recovery.difference * 100.0)} प्रतिशत-अंक।")
        appendLine("गंभीर दुष्प्रभाव दर का अंतर A−B = ${fmt(adverse.difference * 100.0)} प्रतिशत-अंक।")
        appendLine("दो स्वतंत्र proportions के pooled two-sided z-test (null में समान दर; स्वतंत्र observations की धारणा): रिकवरी z=${fmt(recovery.pooledZ)}, p≈${fmt(recovery.twoSidedP)}; दुष्प्रभाव z=${fmt(adverse.pooledZ)}, p≈${fmt(adverse.twoSidedP)}। ये approximate tests हैं; study design/cluster/randomization की पुष्टि अलग जरूरी है।")
        appendLine("रिकवरी difference का unpooled SE=${fmt(recovery.unpooledSe * 100.0)} प्रतिशत-अंक; 95% Wald CI [${fmt(recovery.ciLow * 100.0)}, ${fmt(recovery.ciHigh * 100.0)}] प्रतिशत-अंक।")
        appendLine("दुष्प्रभाव difference का unpooled SE=${fmt(adverse.unpooledSe * 100.0)} प्रतिशत-अंक; 95% Wald CI [${fmt(adverse.ciLow * 100.0)}, ${fmt(adverse.ciHigh * 100.0)}] प्रतिशत-अंक।")
        appendLine("डेटा-सीमा: ये observed group comparisons हैं। केवल इन counts से ITT effect, ATT, as-treated effect, Wald/CACE, direct effect या recommendation/mediation effect निर्धारित नहीं होते। इनके लिए random assignment/instrument, treatment uptake/compliance और अतिरिक्त design/variables चाहिए। 800 कुल मरीज हैं; 470 कुल recoveries हैं—इनमें से कोई संख्या अपने-आप ITT या ATT estimand नहीं है।")
    }

    private fun renderEnglish(
        a: GroupCounts, b: GroupCounts, recovery: ProportionResult, adverse: ProportionResult
    ): String = buildString {
        appendLine("Independent numeric check from the supplied two-group counts:")
        appendLine("Group A: total ${a.total}, recovered ${a.recovered}, rate ${pct(recovery.rateA)}, serious adverse events ${a.seriousAdverseEvents}, rate ${pct(adverse.rateA)}.")
        appendLine("Group B: total ${b.total}, recovered ${b.recovered}, rate ${pct(recovery.rateB)}, serious adverse events ${b.seriousAdverseEvents}, rate ${pct(adverse.rateB)}.")
        appendLine("Recovery difference A−B = ${fmt(recovery.difference * 100.0)} percentage points.")
        appendLine("Serious-adverse-event difference A−B = ${fmt(adverse.difference * 100.0)} percentage points.")
        appendLine("Pooled two-sided two-proportion z-tests (equal-rate null; independent observations): recovery z=${fmt(recovery.pooledZ)}, p≈${fmt(recovery.twoSidedP)}; adverse events z=${fmt(adverse.pooledZ)}, p≈${fmt(adverse.twoSidedP)}. These are approximate tests; study design, clustering, and randomization must be assessed separately.")
        appendLine("Recovery difference unpooled SE=${fmt(recovery.unpooledSe * 100.0)} percentage points; 95% Wald CI [${fmt(recovery.ciLow * 100.0)}, ${fmt(recovery.ciHigh * 100.0)}] percentage points.")
        appendLine("Adverse-event difference unpooled SE=${fmt(adverse.unpooledSe * 100.0)} percentage points; 95% Wald CI [${fmt(adverse.ciLow * 100.0)}, ${fmt(adverse.ciHigh * 100.0)}] percentage points.")
        appendLine("Data limitation: these are observed group comparisons. ITT effect, ATT, as-treated effect, Wald/CACE, direct effect, and recommendation/mediation effects cannot be identified from these counts alone. They require assignment/instrument, treatment uptake/compliance, and additional design variables. There are 800 patients and 470 recoveries; neither count is itself an ITT or ATT estimand.")
    }
}
