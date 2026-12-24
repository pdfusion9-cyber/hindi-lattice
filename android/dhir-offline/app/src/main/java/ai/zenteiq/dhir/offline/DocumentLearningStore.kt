package ai.zenteiq.dhir.offline

import java.io.File
import java.io.OutputStream
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/** Local extracted documents in the exact manifest layout consumed by NeuroCore's Python pipeline. */
class DocumentLearningStore(private val root: File) {
    val documentsDir: File get() = File(root, "documents")

    data class SourceMetadata(
        val sourceUrl: String? = null,
        val licenseId: String = "unreviewed",
        val licenseTermsUrl: String? = null,
        val trainingRightsConfirmed: Boolean = false,
        val personalDataReviewed: Boolean = false
    )

    data class ImportResult(
        val documentId: String,
        val sourceSha256: String,
        val extractedTextSha256: String,
        val characterCount: Int,
        val manifestFile: File,
        val trainingEligible: Boolean
    )

    data class Summary(
        val documentCount: Int,
        val readableDocumentCount: Int,
        val trainingEligibleCount: Int,
        val extractedCharacters: Long,
        val modelWeightsUpdated: Boolean = false
    )

    fun ingest(
        documentName: String,
        sourceBytes: ByteArray,
        extractedText: String,
        metadata: SourceMetadata = SourceMetadata()
    ): ImportResult {
        require(documentName.isNotBlank()) { "document name is required" }
        require(sourceBytes.isNotEmpty()) { "source file is empty" }
        require(extractedText.isNotBlank()) { "document has no extractable text" }
        require(metadata.licenseId.isNotBlank()) { "license identifier is required" }
        require(metadata.sourceUrl == null || metadata.sourceUrl.startsWith("https://")) {
            "source URL must use HTTPS"
        }
        require(metadata.licenseTermsUrl == null || metadata.licenseTermsUrl.startsWith("https://")) {
            "license terms URL must use HTTPS"
        }
        val sourceSha = sha256(sourceBytes)
        val normalizedName = documentName.take(200)
        val textBytes = extractedText.toByteArray(Charsets.UTF_8)
        val textSha = sha256(textBytes)
        val documentId = sha256("$normalizedName:$sourceSha:$textSha".toByteArray(Charsets.UTF_8)).take(32)
        val directory = File(documentsDir, documentId)
        if (!directory.exists() && !directory.mkdirs()) throw IllegalStateException("cannot create local document folder")
        writeAtomic(File(directory, "extracted.txt"), textBytes)
        val manifest = """
            {
              "document_id": ${jsonString(documentId)},
              "source_label": ${jsonString(normalizedName)},
              "source_sha256": ${jsonString(sourceSha)},
              "extracted_text_sha256": ${jsonString(textSha)},
              "extracted_text_file": "extracted.txt",
              "chunk_count": ${(extractedText.length + 1799) / 1800},
              "extracted_at": ${System.currentTimeMillis() / 1000.0},
              "status": "INGESTED_LOCAL_ONLY",
              "raw_source_uploaded": false,
              "model_weights_updated": false,
              "source_url": ${metadata.sourceUrl?.let { jsonString(it) } ?: "null"},
              "license_id": ${jsonString(metadata.licenseId)},
              "license_terms_url": ${metadata.licenseTermsUrl?.let { jsonString(it) } ?: "null"},
              "training_rights_confirmed": ${metadata.trainingRightsConfirmed},
              "personal_data_reviewed": ${metadata.personalDataReviewed}
            }
        """.trimIndent().plus("\n").toByteArray(Charsets.UTF_8)
        val manifestFile = File(directory, "manifest.json")
        writeAtomic(manifestFile, manifest)
        return ImportResult(
            documentId, sourceSha, textSha, extractedText.length, manifestFile,
            metadata.trainingRightsConfirmed && metadata.personalDataReviewed
        )
    }

    fun summary(): Summary {
        val directories = documentsDir.listFiles()?.filter { it.isDirectory } ?: emptyList()
        var readable = 0
        var eligible = 0
        var chars = 0L
        directories.forEach { directory ->
            val text = File(directory, "extracted.txt")
            val manifestFile = File(directory, "manifest.json")
            if (text.isFile && manifestFile.isFile) {
                val length = text.length()
                if (length >= 80L) readable++
                chars += length
                val manifestText = runCatching { manifestFile.readText(Charsets.UTF_8) }.getOrDefault("")
                val rightsConfirmed = Regex("""(?m)^\\s*"training_rights_confirmed"\\s*:\\s*true\\s*,?\\s*$""")
                    .containsMatchIn(manifestText)
                val privacyReviewed = Regex("""(?m)^\\s*"personal_data_reviewed"\\s*:\\s*true\\s*,?\\s*$""")
                    .containsMatchIn(manifestText)
                val licenseId = Regex("""(?m)^\\s*"license_id"\\s*:\\s*"([^"]*)"\\s*,?\\s*$""")
                    .find(manifestText)?.groupValues?.getOrNull(1).orEmpty()
                if (length >= 80L && rightsConfirmed && privacyReviewed &&
                    licenseId.isNotBlank() && licenseId != "unreviewed" && licenseId != "unknown"
                ) eligible++
            }
        }
        return Summary(
            directories.count { File(it, "manifest.json").isFile }, readable, eligible, chars, false
        )
    }

    /** Exports extracted text and provenance; excludes original binary files, chats and weights. */
    fun exportZip(output: OutputStream) {
        val directories = documentsDir.listFiles()?.filter {
            it.isDirectory && File(it, "manifest.json").isFile && File(it, "extracted.txt").isFile
        }?.sortedBy { it.name } ?: emptyList()
        require(directories.isNotEmpty()) { "no extracted documents are ready to export" }
        ZipOutputStream(output.buffered()).use { zip ->
            val guide = """
                NeuroCore local document training bundle

                This ZIP contains documents/<id>/manifest.json and extracted.txt.
                Review each source's ownership, license and personal-data status.
                Run from models/neurocore_edge:

                python document_learning.py --documents-dir /path/to/documents --output-dir ./user_document_corpus --confirm-training-consent --confirm-rights --confirm-personal-data-reviewed --confirm-local-only --max-optimizer-steps 8

                Inspect dataset_manifest.json, training_approval.json, and all hashes.
                Then use train_document_dense.py on a suitable CPU/GPU training host.
                Android document import/export does NOT update model weights.
                Parquet/Arrow datasets must first be converted to text/JSONL/CSV.
            """.trimIndent().plus("\n")
            zip.putNextEntry(ZipEntry("TRAINING_README.txt"))
            zip.write(guide.toByteArray(Charsets.UTF_8))
            zip.closeEntry()
            directories.forEach { directory ->
                listOf("manifest.json", "extracted.txt").forEach { name ->
                    zip.putNextEntry(ZipEntry("documents/${directory.name}/$name"))
                    File(directory, name).inputStream().use { it.copyTo(zip) }
                    zip.closeEntry()
                }
            }
            zip.finish()
        }
    }

    private fun writeAtomic(target: File, bytes: ByteArray) {
        val temporary = File(target.parentFile, target.name + ".tmp")
        temporary.writeBytes(bytes)
        if (target.exists() && !target.delete()) {
            temporary.delete()
            throw IllegalStateException("cannot replace local document file")
        }
        if (!temporary.renameTo(target)) {
            temporary.copyTo(target, overwrite = true)
            temporary.delete()
        }
    }

    private fun jsonString(value: String): String = buildString {
        append('"')
        value.forEach { char ->
            when (char) {
                '"' -> append("\\\"")
                '\\' -> append("\\\\")
                '\n' -> append("\\n")
                '\r' -> append("\\r")
                '\t' -> append("\\t")
                else -> if (char.code < 0x20) append("\\u%04x".format(char.code)) else append(char)
            }
        }
        append('"')
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
}