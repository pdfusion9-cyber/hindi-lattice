package ai.zenteiq.dhir.offline

import java.io.File

/**
 * Small offline lexical retriever over text extracted from imported datasets.
 * It supplies evidence snippets to prompts; it does not update model weights.
 */
object LocalDatasetLibrary {
    fun recall(directory: File, query: String, maxChars: Int = 7000): String {
        if (!directory.exists() || query.isBlank()) return ""
        val terms = tokens(query).toSet()
        if (terms.isEmpty()) return ""
        val candidates = mutableListOf<Pair<Int, String>>()
        directory.walkTopDown()
            .filter { it.isFile && it.extension.equals("txt", ignoreCase = true) }
            .take(500)
            .forEach { file ->
                val text = runCatching { file.readText() }.getOrNull() ?: return@forEach
                chunk(text).forEach { part ->
                    val partTerms = tokens(part).toSet()
                    val overlap = terms.intersect(partTerms).size
                    if (overlap > 0) {
                        val manifest = File(file.parentFile, "manifest.json")
                        val label = runCatching {
                            org.json.JSONObject(manifest.readText(Charsets.UTF_8))
                                .optString("source_label", file.parentFile?.name ?: file.name)
                        }.getOrDefault(file.parentFile?.name ?: file.name).ifBlank { file.name }
                        candidates += overlap to ("[Dataset: $label]\n" + part)
                    }
                }
            }
        val selected = candidates.sortedByDescending { it.first }.take(5)
        val output = StringBuilder()
        for ((_, part) in selected) {
            if (output.length + part.length > maxChars) {
                val remaining = maxChars - output.length
                if (remaining > 100) output.append(part.take(remaining))
                break
            }
            if (output.isNotEmpty()) output.append("\n\n")
            output.append(part)
        }
        return output.toString()
    }

    private fun tokens(text: String): List<String> =
        Regex("[\\p{L}\\p{N}]{2,}").findAll(text.lowercase()).map { it.value }.toList()

    private fun chunk(text: String, size: Int = 1100): List<String> {
        val normalized = text.replace("\r\n", "\n").replace("\r", "\n").trim()
        if (normalized.isEmpty()) return emptyList()
        return normalized.chunked(size)
    }
}
