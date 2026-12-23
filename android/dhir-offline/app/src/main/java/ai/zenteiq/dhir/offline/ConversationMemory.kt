package ai.zenteiq.dhir.offline

import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.charset.StandardCharsets
import java.util.ArrayDeque
import java.util.Base64

/**
 * Append-only, private, per-chat conversation archive.
 * The complete transcript remains on disk; only bounded excerpts are loaded
 * into the model's finite context window when a continuation is requested.
 */
class ConversationMemory(private val archive: File) {
    private data class Entry(
        val sequence: Long,
        val timestamp: Long,
        val role: String,
        val text: String
    )

    fun hasArchive(): Boolean = archive.isFile && archive.length() > 0L

    @Synchronized
    fun append(role: String, text: String) {
        if (role.isBlank() || text.isBlank()) return
        archive.parentFile?.mkdirs()
        val sequence = nextSequence()
        val encoded = Base64.getEncoder().encodeToString(text.toByteArray(StandardCharsets.UTF_8))
        val line = sequence.toString() + "|" + System.currentTimeMillis() + "|" +
            role + "|" + encoded + "\n"
        FileOutputStream(archive, true).use { output ->
            output.write(line.toByteArray(StandardCharsets.UTF_8))
            output.flush()
            output.fd.sync()
        }
    }

    fun readRecent(limit: Int = 80): List<ChatMessage> {
        require(limit > 0)
        val recent = ArrayDeque<ChatMessage>()
        forEachEntry { entry ->
            if (recent.size == limit) recent.removeFirst()
            recent.addLast(ChatMessage(entry.text, entry.role.startsWith("assistant")))
        }
        return recent.toList()
    }

    /** Searches the complete archive and returns bounded, relevant context. */
    fun recallContext(query: String, maxChars: Int = 6_000, maxMatches: Int = 8): String {
        require(maxChars > 0 && maxMatches > 0)
        val terms = tokenize(query).toSet()
        val recent = ArrayDeque<Entry>()
        val ranked = mutableListOf<Pair<Double, Entry>>()
        var latestSequence = 0L

        forEachEntry { entry ->
            latestSequence = maxOf(latestSequence, entry.sequence)
            if (recent.size == 8) recent.removeFirst()
            recent.addLast(entry)

            if (terms.isNotEmpty()) {
                val entryTerms = tokenize(entry.text).toSet()
                val overlap = terms.count { it in entryTerms }
                if (overlap > 0) {
                    val recency = entry.sequence.toDouble() / maxOf(1L, latestSequence).toDouble()
                    ranked.add((overlap.toDouble() + recency * 0.25) to entry)
                    ranked.sortByDescending { it.first }
                    if (ranked.size > maxMatches) ranked.removeAt(ranked.lastIndex)
                }
            }
        }

        val selected = linkedMapOf<Long, Entry>()
        ranked.forEach { selected[it.second.sequence] = it.second }
        recent.forEach { selected[it.sequence] = it }
        if (selected.isEmpty()) return ""

        val blocks = mutableListOf<String>()
        var used = 0
        for (entry in selected.values.sortedByDescending { it.sequence }) {
            val roleLabel = if (entry.role.startsWith("assistant")) "Dhīr" else "User"
            val snippet = if (entry.text.length > 1_600) "…" + entry.text.takeLast(1_600) else entry.text
            val block = "[" + roleLabel + " | turn " + entry.sequence + "]\n" + snippet
            if (used + block.length > maxChars) {
                val remaining = maxChars - used
                if (remaining > 180) blocks.add(block.takeLast(remaining))
                break
            }
            blocks.add(block)
            used += block.length + 2
        }
        return blocks.asReversed().joinToString("\n\n")
    }

    fun search(query: String, maxResults: Int = 30): List<String> {
        if (query.isBlank()) return emptyList()
        require(maxResults > 0)
        val matches = ArrayDeque<String>()
        forEachEntry { entry ->
            if (entry.text.contains(query, ignoreCase = true)) {
                if (matches.size == maxResults) matches.removeFirst()
                matches.addLast(entry.text)
            }
        }
        return matches.toList().asReversed()
    }

    fun exportTranscript(): String {
        val output = StringBuilder()
        forEachEntry { entry ->
            val role = if (entry.role.startsWith("assistant")) "Dhīr" else "You"
            if (output.isNotEmpty()) output.append("\n\n")
            output.append(role).append(":\n").append(entry.text)
        }
        return output.toString()
    }

    @Synchronized
    fun clear() {
        if (archive.exists() && !archive.delete()) {
            throw IllegalStateException("Could not delete conversation memory archive")
        }
    }

    private fun nextSequence(): Long {
        var last = 0L
        forEachEntry { last = maxOf(last, it.sequence) }
        return last + 1L
    }

    private inline fun forEachEntry(action: (Entry) -> Unit) {
        if (!archive.isFile) return
        FileInputStream(archive).bufferedReader(StandardCharsets.UTF_8).useLines { lines ->
            lines.forEach { line ->
                val fields = line.split('|', limit = 4)
                if (fields.size == 4) {
                    val sequence = fields[0].toLongOrNull() ?: return@forEach
                    val timestamp = fields[1].toLongOrNull() ?: return@forEach
                    val role = fields[2]
                    val text = try {
                        String(Base64.getDecoder().decode(fields[3]), StandardCharsets.UTF_8)
                    } catch (_: IllegalArgumentException) {
                        return@forEach
                    }
                    action(Entry(sequence, timestamp, role, text))
                }
            }
        }
    }

    private fun tokenize(value: String): List<String> =
        Regex("[\\p{L}\\p{N}]{2,}")
            .findAll(value.lowercase())
            .map { it.value }
            .filterNot { it in STOP_WORDS }
            .toList()

    companion object {
        private val STOP_WORDS = setOf(
            "the", "and", "for", "that", "with", "this", "from", "have", "what",
            "when", "where", "which", "while", "then", "than", "into", "your",
            "आप", "और", "यह", "वह", "का", "की", "के", "में", "से", "है", "था",
            "थे", "हैं", "को", "पर", "एक", "भी", "तो", "कि", "कर", "करें"
        )
    }
}
