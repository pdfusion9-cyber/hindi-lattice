package ai.zenteiq.dhir.offline

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.ByteArrayInputStream
import java.util.zip.ZipInputStream

/**
 * Lightweight, dependency-free text extraction for local dataset ingestion.
 * PDF files are preserved as binary sources here; OCR/PDF parsing is deliberately
 * not faked and can be added through a dedicated parser dependency later.
 */
object DatasetTextExtractor {
    fun extract(context: Context, uri: Uri, mimeType: String, bytes: ByteArray): String {
        val displayName = context.contentResolver.query(
            uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null
        )?.use { if (it.moveToFirst()) it.getString(0) else "" }.orEmpty()
        val extension = displayName.substringAfterLast('.', "").lowercase()
        if (bytes.isEmpty() || bytes.any { it == 0.toByte() }) {
            return extractOfficeArchive(extension, bytes)
        }
        return when {
            extension in setOf("docx", "pptx", "xlsx", "odt") ->
                extractOfficeArchive(extension, bytes)
            mimeType.startsWith("text/") ||
                extension in setOf("txt", "md", "csv", "tsv", "json", "xml", "html", "htm", "yaml", "yml", "jsonl") ->
                decodeText(bytes, extension)
            mimeType == "application/pdf" || extension == "pdf" -> ""
            else -> decodeText(bytes, extension)
        }
    }

    private fun decodeText(bytes: ByteArray, extension: String): String {
        val raw = bytes.toString(Charsets.UTF_8).removePrefix("\uFEFF")
        return when (extension) {
            "html", "htm" -> raw
                .replace(Regex("(?is)<script.*?</script>|<style.*?</style>"), " ")
                .replace(Regex("(?i)<br\\s*/?>|</p>|</div>|</li>"), "\\n")
                .replace(Regex("<[^>]+>"), " ")
                .replace("&nbsp;", " ")
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace(Regex("[ \\t]+"), " ")
            else -> raw
        }.trim()
    }

    private fun extractOfficeArchive(extension: String, bytes: ByteArray): String {
        if (bytes.isEmpty()) return ""
        val wanted = when (extension) {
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
                        val xml = zip.readBytes().toString(Charsets.UTF_8)
                        val text = xml
                            .replace(Regex("(?i)</w:p>|</a:p>|</text:p>|</row>|</c>"), "\\n")
                            .replace(Regex("<[^>]+>"), " ")
                            .replace("&amp;", "&")
                            .replace("&lt;", "<")
                            .replace("&gt;", ">")
                            .replace("&quot;", "\\\"")
                            .replace("&apos;", "'")
                            .replace(Regex("[ \\t]+"), " ")
                            .trim()
                        if (text.isNotBlank()) pieces += text
                    }
                    zip.closeEntry()
                    entry = zip.nextEntry
                }
            }
            pieces.joinToString("\\n\\n")
        } catch (_: Exception) {
            ""
        }
    }
}
