package ai.zenteiq.dhir.offline

import org.junit.Assert.*
import org.junit.Test

class TwoGroupStatsCalculatorTest {
    private val hindiPrompt = """
        1. सभी संख्याएँ:
        - समूह A: नई दवा लेने वाले: 400 मरीज, ठीक हुए 250
        - समूह B: नई दवा नहीं लेने वाले: 400 मरीज, ठीक हुए 220
        - समूह A: गंभीर दुष्प्रभाव: 24
        - समूह B: गंभीर दुष्प्रभाव: 12
    """.trimIndent()

    @Test fun parsesTheExampleAndRecomputesRates() {
        val audit = TwoGroupStatsCalculator.auditFromPrompt(hindiPrompt)
        assertNotNull(audit)
        audit!!
        assertEquals(400, audit.groupA.total)
        assertEquals(250, audit.groupA.recovered)
        assertEquals(24, audit.groupA.seriousAdverseEvents)
        assertEquals(400, audit.groupB.total)
        assertEquals(220, audit.groupB.recovered)
        assertEquals(12, audit.groupB.seriousAdverseEvents)
        assertEquals(0.625, audit.recovery.rateA, 1e-12)
        assertEquals(0.55, audit.recovery.rateB, 1e-12)
        assertEquals(0.075, audit.recovery.difference, 1e-12)
        assertEquals(0.06, audit.adverseEvents.rateA, 1e-12)
        assertEquals(0.03, audit.adverseEvents.rateB, 1e-12)
        assertEquals(0.03, audit.adverseEvents.difference, 1e-12)
    }

    @Test fun recomputesApproximatePValuesFromSeparateOutcomes() {
        val audit = TwoGroupStatsCalculator.auditFromPrompt(hindiPrompt)!!
        assertEquals(0.0312, audit.recovery.twoSidedP, 0.001)
        assertEquals(0.0407, audit.adverseEvents.twoSidedP, 0.001)
        assertNotEquals(audit.recovery.twoSidedP, audit.adverseEvents.twoSidedP, 1e-6)
    }

    @Test fun reportRejectsUnsupportedCausalEstimates() {
        val report = TwoGroupStatsCalculator.auditFromPrompt(hindiPrompt)!!.report
        assertTrue(report.contains("ITT effect"))
        assertTrue(report.contains("Wald/CACE"))
        assertTrue(report.contains("determined"))
        assertTrue(report.contains("470"))
        assertTrue(report.contains("800"))
    }

    @Test fun hindiTwoGroupPromptProducesVerifiedReportWithoutCausalEstimates() {
        val audit = TwoGroupStatsCalculator.auditFromPrompt(hindiPrompt)!!
        assertTrue(audit.report.contains("62.50%"))
        assertTrue(audit.report.contains("55.00%"))
        assertTrue(audit.report.contains("7.50"))
        assertTrue(audit.report.contains("ITT effect"))
        assertTrue(audit.report.contains("Wald/CACE"))
    }

    @Test fun malformedCountsAreRejected() {
        val malformed = hindiPrompt.replace("400 मरीज, ठीक हुए 250", "400 मरीज, ठीक हुए 450")
        assertNull(TwoGroupStatsCalculator.auditFromPrompt(malformed))
    }
}
