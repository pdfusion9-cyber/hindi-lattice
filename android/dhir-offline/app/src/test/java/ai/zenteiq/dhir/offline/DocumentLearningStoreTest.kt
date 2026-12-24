package ai.zenteiq.dhir.offline

import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipInputStream
import java.nio.file.Files
import org.junit.Assert.*
import org.junit.Test

class DocumentLearningStoreTest {
    private fun temporaryDirectory(prefix: String): File = Files.createTempDirectory(prefix).toFile()
    @Test fun importWritesPipelineCompatibleHashesAndManifest() {
        val root = temporaryDirectory("dhir-doc-store-")
        try {
            val store = DocumentLearningStore(root)
            val source = "my local PDF bytes".toByteArray()
            val text = ("यह एक परीक्षण दस्तावेज़ है। ".repeat(20))
            val result = store.ingest("notes.pdf", source, text)
            assertEquals(64, result.sourceSha256.length)
            assertEquals(64, result.extractedTextSha256.length)
            assertTrue(File(result.manifestFile.parentFile, "extracted.txt").isFile)
            val manifest = result.manifestFile.readText()
            assertTrue(manifest.contains("\"status\": \"INGESTED_LOCAL_ONLY\""))
            assertTrue(manifest.contains("\"model_weights_updated\": false"))
            assertTrue(manifest.contains(result.sourceSha256))
            assertTrue(manifest.contains(result.extractedTextSha256))
            assertEquals(1, store.summary().documentCount)
            assertEquals(1, store.summary().readableDocumentCount)
            assertFalse(store.summary().modelWeightsUpdated)
        } finally { root.deleteRecursively() }
    }

    @Test fun exportIncludesExtractedTextAndTrainingInstructionsOnly() {
        val root = temporaryDirectory("dhir-doc-export-")
        try {
            val store = DocumentLearningStore(root)
            store.ingest("a.txt", "original bytes".toByteArray(), "This document has useful extracted training text. ".repeat(12))
            val output = ByteArrayOutputStream()
            store.exportZip(output)
            val entries = mutableMapOf<String, String>()
            ZipInputStream(output.toByteArray().inputStream()).use { zip ->
                var entry = zip.nextEntry
                while (entry != null) {
                    entries[entry.name] = zip.readBytes().toString(Charsets.UTF_8)
                    zip.closeEntry()
                    entry = zip.nextEntry
                }
            }
            assertTrue(entries.containsKey("TRAINING_README.txt"))
            assertTrue(entries.keys.any { it.endsWith("/manifest.json") })
            assertTrue(entries.keys.any { it.endsWith("/extracted.txt") })
            assertTrue(entries["TRAINING_README.txt"]!!.contains("does NOT update model weights"))
            assertFalse(entries.keys.any { it.endsWith(".gguf") })
        } finally { root.deleteRecursively() }
    }

    @Test fun summaryCountsApprovedTrainingDocumentsWithoutAndroidJsonRuntime() {
        val root = temporaryDirectory("dhir-doc-approved-")
        try {
            val store = DocumentLearningStore(root)
            val metadata = DocumentLearningStore.SourceMetadata(
                sourceUrl = "https://example.org/dataset.txt",
                licenseId = "CC-BY-4.0",
                trainingRightsConfirmed = true,
                personalDataReviewed = true
            )
            store.ingest(
                "approved.txt",
                "source bytes".toByteArray(),
                "Approved educational text for training. ".repeat(8),
                metadata
            )
            val summary = store.summary()
            assertEquals(1, summary.documentCount)
            assertEquals(1, summary.readableDocumentCount)
            assertEquals(1, summary.trainingEligibleCount)
            assertFalse(summary.modelWeightsUpdated)
        } finally { root.deleteRecursively() }
    }


    @Test fun summaryDoesNotCountDocumentsWithoutPerSourceRightsAndPrivacyReview() {
        val root = temporaryDirectory("dhir-doc-rejected-")
        try {
            val store = DocumentLearningStore(root)
            val rightsMissing = DocumentLearningStore.SourceMetadata(
                licenseId = "CC-BY-4.0",
                trainingRightsConfirmed = false,
                personalDataReviewed = true
            )
            val privacyMissing = DocumentLearningStore.SourceMetadata(
                licenseId = "CC-BY-4.0",
                trainingRightsConfirmed = true,
                personalDataReviewed = false
            )
            val text = "Educational source text for review. ".repeat(12)
            store.ingest("rights-missing.txt", "source-a".toByteArray(), text, rightsMissing)
            store.ingest("privacy-missing.txt", "source-b".toByteArray(), text, privacyMissing)
            val summary = store.summary()
            assertEquals(2, summary.documentCount)
            assertEquals(2, summary.readableDocumentCount)
            assertEquals(0, summary.trainingEligibleCount)
            assertFalse(summary.modelWeightsUpdated)
        } finally { root.deleteRecursively() }
    }

    @Test fun emptyOrUnextractableDocumentsAreRejected() {
        val store = DocumentLearningStore(temporaryDirectory("dhir-doc-store-"))
        try {
            store.ingest("empty.txt", byteArrayOf(1), "")
            fail("empty extracted text must be rejected")
        } catch (_: IllegalArgumentException) { }
    }
}