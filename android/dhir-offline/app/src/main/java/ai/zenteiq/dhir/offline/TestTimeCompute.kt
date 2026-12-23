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

    /**
     * Open-ended generation in 20K-token units. The runtime's context is rolling,
     * so a continuation carries a compact summary and the last 1K visible tokens
     * rather than pinning the entire transcript in RAM.
     *
     * A chunk boundary is not treated as answer completion. The chain continues
     * until a natural end marker, user cancellation, recoverable runtime failure
     * exhaustion, or a repeated-output/stall guard.
     */
    fun generateChained(
        engine: InferenceEngine,
        userPrompt: String,
        effort: Effort,
        isComplete: suspend (String) -> Boolean,
        summarize: suspend (String, String) -> String,
        onChunk: suspend (Int, String) -> Unit,
        maxRecoverableRetries: Int = 3,
        maxStalledChunks: Int = 2
    ): Flow<String> = flow {
        require(userPrompt.isNotBlank())
        require(maxRecoverableRetries >= 0 && maxStalledChunks >= 1)
        var chainPrompt = userPrompt
        var compactState = ""
        var retries = 0
        var stalledChunks = 0
        var chunkIndex = 0
        val rollingTail = StringBuilder()

        while (true) {
            val unit = StringBuilder()
            try {
                engine.sendUserPrompt(chainPrompt, TOKEN_CHAIN_UNIT).collect { token ->
                    unit.append(token)
                    rollingTail.append(token)
                    if (rollingTail.length > 16_000) {
                        rollingTail.delete(0, rollingTail.length - 16_000)
                    }
                    emit(token)
                }
            } catch (cancelled: kotlinx.coroutines.CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                if (retries++ >= maxRecoverableRetries) throw failure
                val recoveryPrompt = if (isHindi(userPrompt)) {
                    "पिछला चरण runtime त्रुटि के कारण रुक गया। उसी काम को जारी रखें; पहले से निकले उत्तर को दोहराएँ नहीं। " +
                    "यदि कोई ठोस त्रुटि दिखती है तो उसे सुधारें।\n\nमूल अनुरोध:\n$userPrompt\n\nसहेजा गया संदर्भ:\n$compactState\n\nहाल का output:\n$rollingTail\n\nअब सीधे आगे जारी रखें।"
                } else {
                    "The previous generation segment stopped due to a runtime error. Continue the same task; do not repeat the already emitted answer. Correct any concrete mistake.\n\nOriginal request:\n$userPrompt\n\nSaved state:\n$compactState\n\nRecent output:\n$rollingTail\n\nContinue directly."
                }
                chainPrompt = recoveryPrompt
                continue
            }

            retries = 0
            chunkIndex++
            val chunkText = unit.toString().trim()
            onChunk(chunkIndex, chunkText)
            if (chunkText.isBlank()) {
                stalledChunks++
            } else {
                val nextState = summarize(userPrompt, compactState + "\n" + chunkText)
                if (nextState.isBlank() || nextState == compactState) stalledChunks++ else stalledChunks = 0
                compactState = nextState
            }

            // Native runtime distinguishes natural EOS from a full 20K unit.
            // EOS means the task has ended; a full unit automatically continues.
            if (isComplete(userPrompt + "\n" + compactState + "\n" + rollingTail)) break
            if (stalledChunks >= maxStalledChunks) {
                emit("\n[Dhīr: continuation stopped because repeated segments made no progress. Tap Continue to retry.]")
                break
            }

            chainPrompt = if (isHindi(userPrompt)) {
                "यह पिछले 20,000-token चरण का continuation है। मूल काम पूरा होने तक आगे बढ़ें। " +
                "पहले उत्तर को दोहराएँ नहीं; compact state और हाल के tokens का उपयोग करें। " +
                "यदि पहले चरण में गलती है तो स्पष्ट रूप से सुधारें।\n\nमूल अनुरोध:\n$userPrompt\n\nसार/सहेजा गया state:\n$compactState\n\nहाल के tokens:\n$rollingTail\n\nअगला चरण सीधे जारी करें।"
            } else {
                "Continue the previous 20,000-token generation unit until the original task is complete. " +
                "Do not repeat earlier output; use compact state and recent tokens. Correct earlier mistakes explicitly if needed.\n\n" +
                "Original request:\n$userPrompt\n\nCompact saved state:\n$compactState\n\nRecent tokens:\n$rollingTail\n\nContinue with the next segment directly."
            }
        }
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
