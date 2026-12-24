package ai.zenteiq.dhir.offline

import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/** Direct HTTPS dataset-file downloader; deliberately does not crawl or run remote dataset scripts. */
object DatasetDownloader {
    const val MAX_DOWNLOAD_BYTES = 128L * 1024L * 1024L

    data class Downloaded(val fileName: String, val sourceUrl: String, val bytes: ByteArray, val contentType: String)

    fun download(source: String, maxBytes: Long = MAX_DOWNLOAD_BYTES): Downloaded {
        require(source.startsWith("https://", ignoreCase = true)) { "Only HTTPS direct file URLs are supported" }
        require(maxBytes in 1..MAX_DOWNLOAD_BYTES) { "download limit must be 1..128 MiB" }
        var current = URL(source)
        repeat(5) { redirect ->
            require(current.protocol.equals("https", true)) { "HTTPS downgrade/redirect rejected" }
            val connection = current.openConnection() as HttpURLConnection
            connection.connectTimeout = 15_000
            connection.readTimeout = 30_000
            connection.instanceFollowRedirects = false
            connection.setRequestProperty("User-Agent", "DhirAI-DatasetImport/1.0")
            val code = connection.responseCode
            if (code in 300..399) {
                val location = connection.getHeaderField("Location") ?: throw IllegalArgumentException("redirect has no Location")
                connection.disconnect()
                current = URL(current, location)
                if (redirect == 4) throw IllegalArgumentException("too many redirects")
                require(current.protocol.equals("https", true)) { "HTTPS downgrade/redirect rejected" }
                return@repeat
            }
            if (code !in 200..299) {
                connection.disconnect()
                throw IllegalArgumentException("HTTP download failed: $code")
            }
            val length = connection.contentLengthLong
            if (length > maxBytes) {
                connection.disconnect()
                throw IllegalArgumentException("dataset file exceeds 128 MiB limit")
            }
            val output = java.io.ByteArrayOutputStream()
            connection.inputStream.use { input ->
                val buffer = ByteArray(8192)
                while (true) {
                    val count = input.read(buffer)
                    if (count < 0) break
                    if (output.size().toLong() + count > maxBytes) throw IllegalArgumentException("download exceeded 128 MiB safety limit")
                    output.write(buffer, 0, count)
                }
            }
            val disposition = connection.getHeaderField("Content-Disposition").orEmpty()
            val fileName = Regex("filename\\*?=(?:UTF-8''|\"?)([^\";]+)", RegexOption.IGNORE_CASE)
                .find(disposition)?.groupValues?.get(1)?.substringAfterLast('/')?.take(180)
                ?: current.path.substringAfterLast('/').takeIf { it.isNotBlank() }
                ?: "dataset.txt"
            val mime = connection.contentType ?: "application/octet-stream"
            connection.disconnect()
            return Downloaded(fileName, source, output.toByteArray(), mime)
        }
        throw IllegalArgumentException("dataset download did not complete")
    }
}