package ai.zenteiq.dhir.offline

import com.arm.aichat.InferenceEngine
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.flow

/**
 * Bounded same-model text-space test-time compute.
 *
 * Draft/review/revision reuse one loaded InferenceEngine and its same GGUF weights.
 * This is not a trained latent recurrent block or an independent fact verifier.
 */
object TestTimeCompute {
    enum class Effort { FAST, AUTO, DEEP }

    const val TOKEN_CHAIN_UNIT = 20_000
    const val MAX_CHAIN_SEGMENTS = Int.MAX_VALUE

    data class Plan(
        val effort: Effort,
        val passes: Int,
        val reason: String,
        val draftTokens: Int,
        val critiqueTokens: Int,
        val finalTokens: Int
    )

    fun plan(prompt: String, effort: Effort, maxNewTokens: Int): Plan {
        require(prompt.isNotBlank()) { "prompt must not be blank" }
        require(maxNewTokens in 1..20_000) { "maxNewTokens must be in 1..20,000" }
        val lower = prompt.lowercase()
        val complexWords = listOf(
            "step by step", "multi-step", "compare", "derive", "prove", "calculate",
            "evaluate", "analyze", "analyse", "reason", "plan", "debug",
            "कदम दर कदम", "चरणबद्ध", "तर्क", "विश्लेषण", "तुलना", "गणना",
            "सिद्ध", "कारण", "योजना", "जाँचें", "सत्यापित", "समझाइए"
        )
        var score = complexWords.count { lower.contains(it) }.coerceAtMost(3)
        val nums = Regex("""(?<!\w)\d+(?:[.,]\d+)?%?""").findAll(lower).count()
        if (nums >= 3) score += 2 else if (nums >= 2) score += 1
        val conditions = listOf("if ", "when ", "unless ", "otherwise", "before", "after", "यदि", "जब", "तब", "अन्यथा", "पहले", "बाद")
            .count { lower.contains(it) }
        if (conditions >= 2) score++
        if (prompt.split(Regex("""[.!?।;]+""")).count { it.isNotBlank() } >= 3) score++
        if (prompt.split(Regex("""\s+""")).size >= 55) score++

        val passes = when (effort) {
            Effort.FAST -> 1
            Effort.AUTO -> if (score >= 2) 2 else 1
            Effort.DEEP -> 3
        }
        val reason = when {
            effort == Effort.FAST -> "fast_single_pass"
            effort == Effort.DEEP -> "explicit_deep_three_pass"
            passes == 2 -> "complexity_auto_refine"
            else -> "simple_auto_single_pass"
        }
        return Plan(
            effort = effort,
            passes = passes,
            reason = reason,
            draftTokens = maxNewTokens,
            critiqueTokens = minOf(96, maxOf(48, maxNewTokens / 4)),
            finalTokens = minOf(maxNewTokens, 512)
        )
    }

    fun generate(
        engine: InferenceEngine,
        userPrompt: String,
        maxNewTokens: Int,
        effort: Effort
    ): Flow<String> = flow {
        val selected = plan(userPrompt, effort, maxNewTokens)
        val draft = runPass(engine, userPrompt, selected.draftTokens)
        if (draft.isBlank()) {
            emit("Dhīr का पहला मसौदा खाली रहा।")
            return@flow
        }
        if (selected.passes == 1) {
            emit(draft)
            return@flow
        }

        val critiquePrompt = if (isHindi(userPrompt)) {
            "इस उत्तर की ठोस त्रुटियाँ, छूटी शर्तें, गलत गणना और अप्रमाणित दावे जाँचें। " +
                "केवल संक्षिप्त सुधार-सूची दें; निजी आंतरिक विचार न लिखें।\n\nप्रश्न:\n$userPrompt\n\nमसौदा:\n$draft"
        } else {
            "Audit this answer for concrete errors, omitted constraints, wrong calculations " +
                "and unsupported claims. Return a concise correction list only; do not reveal " +
                "private internal reasoning.\n\nQuestion:\n$userPrompt\n\nDraft:\n$draft"
        }

        if (selected.passes == 2) {
            val revisePrompt = if (isHindi(userPrompt)) {
                "मूल प्रश्न और पहले मसौदे को फिर जाँचें, वास्तविक त्रुटियाँ सुधारें और केवल " +
                    "बेहतर अंतिम उत्तर दें। मसौदे को सही मानकर न चलें।\n\nप्रश्न:\n$userPrompt\n\nमसौदा:\n$draft"
            } else {
                "Review the original request and first draft, correct actual errors, and return " +
                    "only the improved answer. Do not assume the draft is correct.\n\nQuestion:\n$userPrompt\n\nDraft:\n$draft"
            }
            val revised = runPass(engine, revisePrompt, selected.finalTokens)
            emit(if (revised.isBlank()) draft else revised)
            return@flow
        }

        val critique = runPass(engine, critiquePrompt, selected.critiqueTokens)
        val revisionPrompt = if (isHindi(userPrompt)) {
            "मूल प्रश्न, मसौदा और जाँच रिपोर्ट देखें। रिपोर्ट को अंधाधुंध सही न मानें; " +
                "केवल उचित सुधार अपनाएँ। केवल अंतिम उत्तर दें।\n\nप्रश्न:\n$userPrompt\n\nमसौदा:\n$draft\n\nजाँच:\n$critique"
        } else {
            "Use the original request, draft, and audit. Do not blindly accept the audit; " +
                "apply only justified corrections and return the final answer.\n\nQuestion:\n$userPrompt\n\nDraft:\n$draft\n\nAudit:\n$critique"
        }
        val revised = runPass(engine, revisionPrompt, selected.finalTokens)
        emit(if (revised.isBlank()) draft else revised)
    }

    private suspend fun runPass(
        engine: InferenceEngine,
        prompt: String,
        tokenCap: Int
    ): String {
        val result = StringBuilder()
        engine.sendUserPrompt(prompt, tokenCap).collect { token ->
            result.append(token)
        }
        return result.toString().trim()
    }

    private fun isHindi(text: String): Boolean =
        text.any { it in '\u0900'..'\u097F' }
}
