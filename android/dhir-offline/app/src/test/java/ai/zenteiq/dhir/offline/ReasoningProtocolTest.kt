package ai.zenteiq.dhir.offline

import org.junit.Assert.assertTrue
import org.junit.Test

class ReasoningProtocolTest {
    private val sample = """
        Group A: 400 patients, 250 recovered, 24 serious adverse events.
        Group B: 400 patients, 220 recovered, 12 serious adverse events.
        The prompt asks for ITT, ATT, CACE/Wald, direct and recommendation effects.
    """.trimIndent()

    @Test fun auditSeparatesCountsFromEstimands() {
        val audit = ReasoningProtocol.auditPrompt(sample, "ITT = 800; ATT = 470; CACE = 330")
        assertTrue(audit.contains("ITT"))
        assertTrue(audit.contains("ATT"))
        assertTrue(audit.contains("CACE"))
        assertTrue(audit.contains("do not invent"))
    }

    @Test fun systemProtocolRequiresMissingDataToBeFlagged() {
        val prompt = ReasoningProtocol.SYSTEM_ADDENDUM
        assertTrue(prompt.contains("cannot be determined"))
        assertTrue(prompt.contains("treatment uptake"))
        assertTrue(prompt.contains("Direct, indirect, mediation"))
        assertTrue(prompt.contains("percentage-point"))
    }

    @Test fun hindiAuditNamesWaldAndDenominatorChecks() {
        val audit = ReasoningProtocol.auditPrompt("दवा के आँकड़ों से Wald CACE निकालें", "ATT = 470")
        assertTrue(audit.contains("denominator"))
        assertTrue(audit.contains("CACE"))
        assertTrue(audit.contains("अनुमान संभव नहीं"))
    }
}
