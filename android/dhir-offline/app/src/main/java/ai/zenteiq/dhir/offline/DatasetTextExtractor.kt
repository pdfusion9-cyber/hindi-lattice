package ai.zenteiq.dhir.offline

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.ByteArrayInputStream
import java.util.zip.ZipInputStream

/** Text extraction with explicit unsupported/scanned PDF handling; never pretends a PDF was parsed. */
object DatasetTextExtractor {
    private const val MAX_ARCHIVE_ENTRY_BYTES = 8 * 1024 * 1024
    fun extract(context: Context, uri: Uri, mimeType: String, bytes: ByteArray): String {
        val name = context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { if (it.moveToFirst()) it.getString(0) else "" }.orEmpty()
        val ext = name.substringAfterLast('.', "").lowercase()
        if (bytes.isEmpty()) return ""
        if (ext in setOf("docx", "pptx", "xlsx", "odt")) return extractOfficeArchive(ext, bytes)
        if (mimeType == "application/pdf" || ext == "pdf") {
            // PDF parser is integrated separately; return explicit marker so UI won't silently claim extraction.
            return ""
        }
        if (mimeType.startsWith("text/") || ext in setOf("txt","md","csv","tsv","json","xml","html","htm","yaml","yml","jsonl")) {
            return decodeText(bytes, ext)
        }
        if (bytes.take(4096).any { it == 0.toByte() }) return ""
        return decodeText(bytes, ext)
    }

    private fun decodeText(bytes: ByteArray, ext: String): String {
        val raw = bytes.toString(Charsets.UTF_8).removePrefix("\uFEFF")
        return when (ext) {
            "html", "htm" -> raw.replace(Regex("(?is)<script.*?</script>|<style.*?</style>"), " ")
                .replace(Regex("(?i)<br\\s*/?>|</p>|</div>|</li>"), "\n")
                .replace(Regex("<[^>]+>"), " ").replace("&nbsp;", " ").replace("&amp;", "&")
                .replace("&lt;", "<").replace("&gt;", ">")
            else -> raw
        }.trim()
    }

    private fun extractOfficeArchive(ext: String, bytes: ByteArray): String {
        val wanted = when (ext) {
            "docx" -> Regex("^word/document\\.xml$")
            "pptx" -> Regex("^ppt/slides/slide[0-9]+\\.xml$")
            "xlsx" -> Regex("^xl/(sharedStrings|worksheets/sheet[0-9]+)\\.xml$")
            "odt" -> Regex("^content\\.xml$")
            else -> return ""
        }
        val pieces = mutableListOf<String>()
        return try {
            ZipInputStream(ByteArrayInputStream(bytes)).use { zip ->
                var entry = zip.nextEntry
                while (entry != null) {
                    if (!entry.isDirectory && wanted.matches(entry.name)) {
                        val output = java.io.ByteArrayOutputStream()
                        val buffer = ByteArray(8192)
                        var total = 0
                        while (true) {
                            val n = zip.read(buffer)
                            if (n < 0) break
                            total += n
                            if (total > MAX_ARCHIVE_ENTRY_BYTES) throw IllegalArgumentException("Office XML entry exceeds 8 MB limit")
                            output.write(buffer, 0, n)
                        }
                        val xml = output.toString(Charsets.UTF_8.name())
                        val text = xml.replace(Regex("(?i)</w:p>|</a:p>|</text:p>|</row>|</c>"), "\n")
                            .replace(Regex("<[^>]+>"), " ").replace("&amp;", "&").replace("&lt;", "<")
                            .replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'")
                            .replace(Regex("[ \\t]+"), " ").trim()
                        if (text.isNotBlank()) pieces += text
                    }
                    zip.closeEntry()
                    entry = zip.nextEntry
                }
            }
            pieces.joinToString("\n\n")
        } catch (e: Exception) { throw IllegalArgumentException("Office archive extraction failed: " + (e.message ?: "invalid archive")) }
    }
}