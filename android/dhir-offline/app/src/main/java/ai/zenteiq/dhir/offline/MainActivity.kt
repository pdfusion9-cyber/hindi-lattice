package ai.zenteiq.dhir.offline

import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.net.Uri
import android.media.projection.MediaProjectionManager
import android.speech.RecognizerIntent
import android.view.WindowManager
import android.view.Gravity
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.PopupMenu
import android.widget.Toast
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.WindowCompat
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.arm.aichat.AiChat
import com.arm.aichat.InferenceEngine
import com.google.android.material.button.MaterialButton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.Locale
import java.util.UUID
import ai.zenteiq.dhir.offline.TestTimeCompute
import android.content.ContentValues
import android.provider.MediaStore

class MainActivity : AppCompatActivity() {
    private lateinit var statusView: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var chatList: RecyclerView
    private lateinit var promptInput: EditText
    private lateinit var sendButton: MaterialButton
    private lateinit var adapter: ChatAdapter
    private lateinit var reasoningModeButton: MaterialButton
    private lateinit var newChatButton: MaterialButton
    private lateinit var historyButton: MaterialButton
    private lateinit var attachButton: MaterialButton
    private lateinit var voiceButton: MaterialButton
    private lateinit var clearButton: MaterialButton
    private lateinit var moreButton: MaterialButton
    private var reasoningEffort: TestTimeCompute.Effort = TestTimeCompute.Effort.AUTO
    private var activeChatId: String = "default"
    private var activeChatTitle: String = "Dhīr Chat"
    private var systemPrompt: String = DEFAULT_SYSTEM_PROMPT
    private val chatSessions = mutableListOf<ChatSession>()
    private val documentLearningStore by lazy { DocumentLearningStore(File(filesDir, "neurocore_document_learning")) }
    private var lastDocumentLearningStatus = "No document imported yet"

    private val messages = mutableListOf<ChatMessage>()
    private fun memoryFor(chatId: String = activeChatId) =
        ConversationMemory(File(filesDir, "memory/$chatId.transcript.log"))
    private var inference: InferenceEngine? = null
    private val sessionStateFile: File
        get() = File(filesDir, "session/dhir-kv-state.bin")
    private val sessionMetadataFile: File
        get() = File(filesDir, "session/dhir-kv-metadata.bin")
    private val sessionFingerprint: String
        get() = "$MODEL_SHA256|ctx=4096|kv=q8_0|runtime=e4503163bdb5636369779bfebfee742deb2a3a61"
    private var generationJob: Job? = null
    private val modelFile: File
        get() = File(File(filesDir, "models"), MODEL_FILE)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        activeChatId = getSharedPreferences(PREFS, MODE_PRIVATE).getString(ACTIVE_CHAT_KEY, "default") ?: "default"
        activeChatTitle = getSharedPreferences(PREFS, MODE_PRIVATE).getString(ACTIVE_TITLE_KEY, "Dhīr Chat") ?: "Dhīr Chat"
        chatSessions.addAll(readSessions())
        messages.addAll(memoryFor(activeChatId).readRecent())
        if (messages.isEmpty()) messages.addAll(readHistory(activeChatId))
        if (messages.isEmpty()) {
            messages.add(ChatMessage(
                "नमस्ते! मैं मूल Dhīr-2B हूँ। मॉडल इस फोन पर स्थानीय रूप से चलेगा; चैट के लिए इंटरनेट या API की जरूरत नहीं है।",
                false
            ))
        }
        adapter = ChatAdapter(messages) { position, message -> showMessageActions(position, message) }
        WindowCompat.setDecorFitsSystemWindows(window, true)
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)
        setContentView(createInterface())
        startModel()
    }

    private fun createInterface(): LinearLayout {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            fitsSystemWindows = true
            setBackgroundColor(Color.rgb(16, 21, 33))
            setPadding(dp(16), dp(12), dp(16), dp(10))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val titleColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }
        titleColumn.addView(TextView(this).apply {
            text = "Dhīr AI"
            textSize = 25f
            setTextColor(Color.rgb(241, 245, 249))
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
        })
        titleColumn.addView(TextView(this).apply {
            text = "ORIGINAL DENSE 2B  •  ON-DEVICE"
            textSize = 10f
            letterSpacing = 0.08f
            setTextColor(Color.rgb(166, 179, 196))
        })
        header.addView(titleColumn, LinearLayout.LayoutParams(0, -2, 1f))
        newChatButton = smallButton("＋", Color.rgb(44, 57, 75)) { startNewChat() }
        newChatButton.contentDescription = "New chat"
        header.addView(newChatButton, LinearLayout.LayoutParams(dp(42), dp(42)))
        historyButton = smallButton("☰", Color.rgb(44, 57, 75)) { showChatHistory() }
        historyButton.contentDescription = "Chat history"
        header.addView(historyButton, LinearLayout.LayoutParams(dp(42), dp(42)))
        moreButton = smallButton("⋮", Color.rgb(44, 57, 75)) { showMoreOptions() }
        moreButton.contentDescription = "More chat options"
        header.addView(moreButton, LinearLayout.LayoutParams(dp(42), dp(42)))
        header.addView(TextView(this).apply {
            text = "OFFLINE"
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Color.rgb(121, 224, 195))
            setPadding(dp(12), dp(7), dp(12), dp(7))
            background = rounded(Color.rgb(25, 61, 60), 40)
        })
        root.addView(header)

        statusView = TextView(this).apply {
            text = "मूल Dhīr-2B तैयार किया जा रहा है…"
            textSize = 12f
            setTextColor(Color.rgb(166, 179, 196))
            setPadding(dp(2), dp(13), dp(2), dp(5))
        }
        statusView.text = "$activeChatTitle • Offline • Dhīr-2B"
        root.addView(statusView)

        // Screenshot-inspired quick action grid: six compact, accessible shortcuts.
        val quickScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = android.view.View.OVER_SCROLL_NEVER
        }
        val quickRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(5), 0, dp(8))
        }
        val quickActions = listOf(
            Triple("💬", "नया चैट", { startNewChat() }),
            Triple("📄", "दस्तावेज़", { showAttachOptions() }),
            Triple("📷", "स्क्रीनशॉट", { saveChatScreenshot() }),
            Triple("⏺", "रिकॉर्ड", { requestScreenRecording() }),
            Triple("🎓", "सीखें", { showLearningOptions() }),
            Triple("▦", "टूल्स", { showMoreOptions() })
        )
        quickActions.forEach { (symbol, label, action) ->
            val tile = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER
                background = rounded(Color.rgb(27, 39, 60), 18)
                setPadding(dp(14), dp(9), dp(14), dp(9))
                isClickable = true
                isFocusable = true
                setOnClickListener { action() }
                addView(TextView(this@MainActivity).apply {
                    text = symbol
                    textSize = 23f
                    gravity = Gravity.CENTER
                })
                addView(TextView(this@MainActivity).apply {
                    text = label
                    textSize = 11f
                    gravity = Gravity.CENTER
                    setTextColor(Color.rgb(222, 232, 246))
                })
            }
            val lp = LinearLayout.LayoutParams(dp(78), dp(72))
            lp.marginEnd = dp(8)
            quickRow.addView(tile, lp)
        }
        quickScroll.addView(quickRow)
        root.addView(quickScroll, LinearLayout.LayoutParams(-1, -2))

        progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 1000
            progress = 0
            progressTintList = android.content.res.ColorStateList.valueOf(Color.rgb(121, 224, 195))
            progressBackgroundTintList = android.content.res.ColorStateList.valueOf(Color.rgb(35, 46, 62))
            visibility = android.view.View.GONE
        }
        root.addView(progressBar, LinearLayout.LayoutParams(-1, dp(5)))

        chatList = RecyclerView(this).apply {
            layoutManager = LinearLayoutManager(this@MainActivity).apply { stackFromEnd = true }
            adapter = this@MainActivity.adapter
            setPadding(0, dp(10), 0, dp(12))
            clipToPadding = false
            overScrollMode = android.view.View.OVER_SCROLL_IF_CONTENT_SCROLLS
        }
        root.addView(chatList, LinearLayout.LayoutParams(-1, 0, 1f))

        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(4), 0, dp(4))
        }
        attachButton = smallButton("＋", Color.rgb(35, 46, 62)) { showAttachOptions() }
        attachButton.contentDescription = "Attach document or text"
        actionRow.addView(attachButton, LinearLayout.LayoutParams(dp(42), dp(42)))
        voiceButton = smallButton("🎙", Color.rgb(35, 46, 62)) { startVoiceInput() }
        voiceButton.contentDescription = "Voice input"
        actionRow.addView(voiceButton, LinearLayout.LayoutParams(dp(42), dp(42)))
        actionRow.addView(TextView(this).apply {
            text = "  $activeChatTitle"
            textSize = 11f
            setTextColor(Color.rgb(166, 179, 196))
        }, LinearLayout.LayoutParams(0, -2, 1f))
        clearButton = smallButton("⌫", Color.rgb(35, 46, 62)) { clearCurrentChat() }
        clearButton.contentDescription = "Clear current chat"
        actionRow.addView(clearButton, LinearLayout.LayoutParams(dp(42), dp(42)))
        root.addView(actionRow)

        val suggestionStrip = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = android.view.View.OVER_SCROLL_NEVER
        }
        val suggestionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(2), 0, dp(7))
        }
        listOf("समझाइए", "तुलना करें", "सारांश दें", "उदाहरण दें", "कदम-दर-कदम हल") .forEach { suggestion ->
            val chip = TextView(this).apply {
                text = suggestion
                textSize = 12f
                setTextColor(Color.rgb(205, 218, 231))
                setPadding(dp(13), dp(8), dp(13), dp(8))
                background = rounded(Color.rgb(31, 43, 59), 18)
                setOnClickListener {
                    val current = promptInput.text.toString().trim()
                    promptInput.setText(if (current.isEmpty()) "$suggestion: " else "$current\\n$suggestion: ")
                    promptInput.setSelection(promptInput.text.length)
                    promptInput.requestFocus()
                }
            }
            val chipParams = LinearLayout.LayoutParams(-2, -2)
            chipParams.marginEnd = dp(8)
            suggestionRow.addView(chip, chipParams)
        }
        suggestionStrip.addView(suggestionRow)
        root.addView(suggestionStrip, LinearLayout.LayoutParams(-1, -2))

        val composer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(Color.rgb(23, 31, 45), 24)
            setPadding(dp(10), dp(5), dp(6), dp(5))
        }
        promptInput = EditText(this).apply {
            hint = "Dhīr से कुछ पूछें…"
            setHintTextColor(Color.rgb(137, 151, 170))
            setTextColor(Color.rgb(241, 245, 249))
            textSize = 15f
            minLines = 1
            maxLines = 4
            imeOptions = EditorInfo.IME_ACTION_SEND
            setSingleLine(false)
            background = null
            setPadding(dp(8), dp(8), dp(6), dp(8))
            isEnabled = false
        }
        composer.addView(promptInput, LinearLayout.LayoutParams(0, -2, 1f))
        promptInput.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND && generationJob?.isActive != true) {
                sendPrompt()
                true
            } else false
        }
        reasoningModeButton = MaterialButton(this).apply {
            text = "Auto"
            isAllCaps = false
            cornerRadius = dp(18)
            setTextColor(Color.rgb(241, 245, 249))
            backgroundTintList = android.content.res.ColorStateList.valueOf(Color.rgb(44, 57, 75))
            setOnClickListener { showReasoningPicker() }
        }
        composer.addView(reasoningModeButton, LinearLayout.LayoutParams(-2, dp(46)))
        sendButton = MaterialButton(this).apply {
            text = "Send"
            isAllCaps = false
            cornerRadius = dp(18)
            setTextColor(Color.rgb(16, 21, 33))
            backgroundTintList = android.content.res.ColorStateList.valueOf(Color.rgb(121, 224, 195))
            isEnabled = false
            setOnClickListener {
                if (generationJob?.isActive == true) stopGeneration() else sendPrompt()
            }
        }
        composer.addView(sendButton, LinearLayout.LayoutParams(-2, dp(46)))
        root.addView(composer, LinearLayout.LayoutParams(-1, -2))

        val featureScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = android.view.View.OVER_SCROLL_NEVER
        }
        val featureRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(7), 0, dp(2))
        }
        listOf("⚡ तुरंत उत्तर", "💡 गहन सोच", "🌐 सभी भाषाएँ", "📖 लंबा उत्तर", "📊 विश्लेषण").forEachIndexed { index, label ->
            val feature = TextView(this).apply {
                text = label
                textSize = 11f
                gravity = Gravity.CENTER
                setTextColor(Color.rgb(218, 232, 247))
                background = rounded(if (index == 1) Color.rgb(26, 65, 105) else Color.rgb(28, 42, 61), 15)
                setPadding(dp(11), dp(10), dp(11), dp(10))
                setOnClickListener {
                    when (index) {
                        0 -> { reasoningEffort = TestTimeCompute.Effort.AUTO; reasoningModeButton.text = "Auto" }
                        1 -> { reasoningEffort = TestTimeCompute.Effort.DEEP; reasoningModeButton.text = "Deep" }
                        2 -> Toast.makeText(this@MainActivity, "Multilingual Dhīr tokenizer mode", Toast.LENGTH_SHORT).show()
                        3 -> Toast.makeText(this@MainActivity, "Long answers: generation up to 20K tokens; context window remains model/runtime-limited", Toast.LENGTH_LONG).show()
                        4 -> showMoreOptions()
                    }
                }
            }
            val lp = LinearLayout.LayoutParams(-2, -2)
            lp.marginEnd = dp(7)
            featureRow.addView(feature, lp)
        }
        featureScroll.addView(featureRow)
        root.addView(featureScroll, LinearLayout.LayoutParams(-1, -2))

        root.addView(TextView(this).apply {
            text = "Multilingual • native tokenizer • 28 layers • disk KV session"
            textSize = 10f
            gravity = Gravity.CENTER
            setTextColor(Color.rgb(119, 135, 156))
            setPadding(0, dp(8), 0, 0)
        })
        return root
    }

    private fun saveChatScreenshot() {
        try {
            val view = window.decorView.rootView
            val bitmap = android.graphics.Bitmap.createBitmap(
                view.width.coerceAtLeast(1), view.height.coerceAtLeast(1),
                android.graphics.Bitmap.Config.ARGB_8888
            )
            view.draw(android.graphics.Canvas(bitmap))
            val values = android.content.ContentValues().apply {
                put(android.provider.MediaStore.Images.Media.DISPLAY_NAME, "Dhir-chat-" + System.currentTimeMillis() + ".png")
                put(android.provider.MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(android.provider.MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Dhir")
            }
            val uri = contentResolver.insert(android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            if (uri == null) throw IllegalStateException("MediaStore returned no URI")
            contentResolver.openOutputStream(uri)?.use { bitmap.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it) }
            bitmap.recycle()
            Toast.makeText(this, "Screenshot saved to Pictures/Dhir", Toast.LENGTH_LONG).show()
        } catch (e: Exception) {
            Toast.makeText(this, "Screenshot failed: " + (e.message ?: "unknown"), Toast.LENGTH_LONG).show()
        }
    }

    private fun requestScreenRecording() {
        val manager = getSystemService(android.content.Context.MEDIA_PROJECTION_SERVICE) as android.media.projection.MediaProjectionManager
        startActivityForResult(manager.createScreenCaptureIntent(), REQUEST_SCREEN_RECORD)
    }

    private fun showLearningOptions() {
        android.app.AlertDialog.Builder(this)
            .setTitle("Dhīr — सीखें / Dataset")
            .setItems(arrayOf("Dataset / दस्तावेज़ import", "Training status और export", "Memory और बातचीत", "Internet से dataset download")) { _, which ->
                when (which) {
                    0 -> {
                        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                            addCategory(Intent.CATEGORY_OPENABLE)
                            type = "*/*"
                            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("text/plain", "text/markdown", "application/json", "text/csv", "application/pdf"))
                        }
                        startActivityForResult(intent, REQUEST_DATASET)
                    }
                    1 -> showDocumentTrainingStatus()
                    2 -> showChatHistory()
                    3 -> showDatasetDownload()
                }
            }.show()
    }

    private fun showDocumentTrainingStatus() {
        val summary = documentLearningStore.summary()
        val message = "Local docs: ${summary.documentCount}\nReadable: ${summary.readableDocumentCount}\nTraining eligible: ${summary.trainingEligibleCount}\nExtracted chars: ${summary.extractedCharacters}\nChat retrieval: enabled\nWeights updated: NO\nAndroid optimizer: not integrated\n\n" + lastDocumentLearningStatus
        android.app.AlertDialog.Builder(this).setTitle("Document learning status").setMessage(message)
            .setNegativeButton("Close", null).setPositiveButton("Export corpus ZIP") { _, _ -> exportDocumentTrainingBundle() }.show()
    }

    private fun exportDocumentTrainingBundle() {
        if (documentLearningStore.summary().readableDocumentCount == 0) { Toast.makeText(this, "Import a readable document first.", Toast.LENGTH_LONG).show(); return }
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, "NeuroCore-documents-" + System.currentTimeMillis() + ".zip")
            put(MediaStore.Downloads.MIME_TYPE, "application/zip")
            put(MediaStore.Downloads.RELATIVE_PATH, "Download/NeuroCore")
        }
        val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
        if (uri == null) { Toast.makeText(this, "ZIP output failed.", Toast.LENGTH_LONG).show(); return }
        try {
            contentResolver.openOutputStream(uri)?.use { documentLearningStore.exportZip(it) } ?: throw IllegalStateException("ZIP output stream unavailable")
            Toast.makeText(this, "Training corpus exported to Downloads/NeuroCore.", Toast.LENGTH_LONG).show()
        } catch (error: Exception) { contentResolver.delete(uri, null, null); Toast.makeText(this, "Export failed: " + (error.message ?: "unknown"), Toast.LENGTH_LONG).show() }
    }

    private fun showDatasetDownload() {
        val urlInput = EditText(this).apply { hint = "HTTPS direct dataset file URL"; setTextColor(Color.BLACK) }
        val licenseInput = EditText(this).apply { hint = "License ID (CC-BY-4.0 / Apache-2.0)"; setTextColor(Color.BLACK) }
        val rights = android.widget.CheckBox(this).apply { text = "I verified training rights/license"; setTextColor(Color.BLACK) }
        val privacy = android.widget.CheckBox(this).apply { text = "I reviewed personal/sensitive data"; setTextColor(Color.BLACK) }
        val layout = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(18), dp(6), dp(18), dp(6)); addView(urlInput); addView(licenseInput); addView(rights); addView(privacy) }
        android.app.AlertDialog.Builder(this).setTitle("Download dataset (HTTPS, max 128 MiB)").setView(layout)
            .setNegativeButton("Cancel", null).setPositiveButton("Download & import") { _, _ -> lifecycleScope.launch {
                try {
                    setStatus("Downloading dataset over HTTPS…", -1)
                    val downloaded = withContext(Dispatchers.IO) { DatasetDownloader.download(urlInput.text.toString().trim()) }
                    val text = DatasetTextExtractor.extract(this@MainActivity, Uri.parse(downloaded.sourceUrl), downloaded.contentType, downloaded.bytes)
                    if (text.isBlank()) throw IllegalArgumentException("Unsupported/empty extraction; PDF or Parquet/Arrow needs parser/conversion first")
                    val result = documentLearningStore.ingest(downloaded.fileName, downloaded.bytes, text, DocumentLearningStore.SourceMetadata(downloaded.sourceUrl, licenseInput.text.toString().trim().ifBlank { "unreviewed" }, null, rights.isChecked, privacy.isChecked))
                    lastDocumentLearningStatus = "Downloaded/imported: " + result.documentId + " • " + result.characterCount + " chars"
                    setStatus("Dataset imported • provenance saved • weights unchanged", null)
                    Toast.makeText(this@MainActivity, "Dataset imported. Open status/export to prepare training corpus.", Toast.LENGTH_LONG).show()
                } catch (e: Exception) { setStatus("Dataset download/import failed: " + (e.message ?: "unknown"), null) }
            } }.show()
    }

    private fun startModel() {
        lifecycleScope.launch {
            try {
                setStatus("पहली बार मॉडल को फोन के सुरक्षित storage में तैयार किया जा रहा है…", null)
                val localModel = ensureBundledModel()
                setStatus("CPU inference engine शुरू हो रहा है…", null)

                val engine = withContext(Dispatchers.Default) {
                    AiChat.getInferenceEngine(applicationContext)
                }
                inference = engine

                lifecycleScope.launch {
                    engine.state.collect { state ->
                        when (state) {
                            is InferenceEngine.State.Error -> setStatus("Runtime error: " + state.exception.message, null)
                            InferenceEngine.State.LoadingModel -> setStatus("Dhīr की layers map की जा रही हैं…", null)
                            InferenceEngine.State.ModelReady -> setStatus("Dhīr-2B तैयार • 28/28 layers • Offline", null)
                            InferenceEngine.State.Generating -> setStatus("Dhīr सोच रहा है…", null)
                            else -> Unit
                        }
                    }
                }

                setStatus("Dhīr-2B के 28 layers map हो रहे हैं…", null)
                withContext(Dispatchers.IO) {
                    engine.loadModel(localModel.absolutePath)
                }
                // Restore the exact native context only after the matching model is loaded.
                sessionStateFile.parentFile?.mkdirs()
                val restored = engine.restoreSession(
                    sessionStateFileFor(activeChatId).absolutePath,
                    sessionMetadataFileFor(activeChatId).absolutePath,
                    sessionFingerprint
                )
                if (!restored) {
                    engine.setSystemPrompt(systemPrompt)
                }
                if (restored) {
                    setStatus("पिछला context डिस्क से restore हुआ • Offline", null)
                }
                promptInput.isEnabled = true
                sendButton.isEnabled = true
                setStatus("तैयार • मूल Dhīr-2B • 28 layers • Offline", null)
            } catch (error: Exception) {
                setStatus("मॉडल शुरू नहीं हुआ: " + (error.message ?: "अज्ञात त्रुटि"), null)
                addMessage("मॉडल लोड नहीं हो सका। APK में bundled model और runtime build जाँचें।", false)
            }
        }
    }

    private suspend fun ensureBundledModel(): File = withContext(Dispatchers.IO) {
        val target = modelFile
        val marker = File(target.parentFile, "model.sha256")
        if (target.isFile && target.length() > 1_000_000_000L && marker.isFile &&
            marker.readText().trim() == MODEL_SHA256
        ) {
            return@withContext target
        }

        target.parentFile?.mkdirs()
        val temporary = File(target.parentFile, MODEL_FILE + ".partial")
        temporary.delete()

        val expectedLength = assets.openFd(MODEL_ASSET).use { it.length }
        val digest = MessageDigest.getInstance("SHA-256")
        var copied = 0L
        assets.open(MODEL_ASSET).buffered(1024 * 1024).use { input ->
            FileOutputStream(temporary).buffered(1024 * 1024).use { output ->
                val buffer = ByteArray(1024 * 1024)
                while (true) {
                    val count = input.read(buffer)
                    if (count < 0) break
                    output.write(buffer, 0, count)
                    digest.update(buffer, 0, count)
                    copied += count
                    if (copied % (8L * 1024L * 1024L) < buffer.size) {
                        val percent = if (expectedLength > 0) (copied * 1000L / expectedLength).toInt() else 0
                        withContext(Dispatchers.Main) {
                            statusView.text = "मॉडल तैयार हो रहा है… " + (copied / (1024L * 1024L)) + " MB"
                            progressBar.visibility = android.view.View.VISIBLE
                            progressBar.isIndeterminate = expectedLength <= 0
                            if (expectedLength > 0) progressBar.progress = percent
                        }
                    }
                }
            }
        }

        val actualHash = digest.digest().joinToString("") {
            String.format(Locale.ROOT, "%02x", it.toInt() and 0xff)
        }
        if (copied != expectedLength || actualHash != MODEL_SHA256) {
            temporary.delete()
            throw IllegalStateException("Bundled Dhīr model checksum/length verification failed")
        }
        if (target.exists()) target.delete()
        if (!temporary.renameTo(target)) {
            temporary.copyTo(target, overwrite = true)
            temporary.delete()
        }
        marker.writeText(MODEL_SHA256)
        withContext(Dispatchers.Main) {
            progressBar.visibility = android.view.View.GONE
            progressBar.progress = 0
        }
        target
    }

    private fun sendPrompt() {
        val prompt = promptInput.text.toString().trim()
        if (prompt.isEmpty() || generationJob?.isActive == true) return
        promptInput.setText("")
        startGeneration(prompt, addUserMessage = true)
    }

    private fun startGeneration(prompt: String, addUserMessage: Boolean) {
        val engine = inference ?: return
        if (prompt.isBlank() || generationJob?.isActive == true) return
        if (addUserMessage) addMessage(prompt, true)
        val recalled = memoryFor(activeChatId).recallContext(prompt)
        val documentRecall = LocalDatasetLibrary.recall(documentLearningStore.documentsDir, prompt, maxChars = 7000)
        val promptWithMemory = buildString {
            if (recalled.isNotBlank()) append("Relevant archived conversation memory (verbatim excerpts; use when applicable):\n$recalled\n\n")
            if (documentRecall.isNotBlank()) append("Relevant local document excerpts; answer only from evidence, do not invent facts, say if evidence is insufficient:\n$documentRecall\n\n")
            append("Current request:\n$prompt")
        }
        val assistantIndex = messages.size
        messages.add(ChatMessage("", false))
        adapter.notifyItemInserted(assistantIndex)
        chatList.scrollToPosition(assistantIndex)
        sendButton.text = "Stop"
        promptInput.isEnabled = false

        val response = StringBuilder()
        val selectedEffort = reasoningEffort
        setStatus("${selectedEffort.name.lowercase().replaceFirstChar { it.uppercase() }} mode • Dhīr सोच रहा है…", null)
        if (activeChatTitle == "New chat" && messages.count { it.fromUser } == 1) {
            activeChatTitle = prompt.take(36).ifBlank { "New chat" }
        }
        generationJob = lifecycleScope.launch {
            try {
                withContext(Dispatchers.Default) {
                    TestTimeCompute.generate(
                        engine = engine,
                        userPrompt = promptWithMemory,
                        maxNewTokens = MAX_NEW_TOKENS,
                        effort = selectedEffort
                    ).collect { token ->
                        response.append(token)
                        withContext(Dispatchers.Main) {
                            messages[assistantIndex] = ChatMessage(response.toString(), false)
                            adapter.notifyItemChanged(assistantIndex)
                            chatList.scrollToPosition(assistantIndex)
                        }
                    }
                }
            } catch (_: CancellationException) {
                if (response.isEmpty()) response.append("उत्तर रोक दिया गया।")
                messages[assistantIndex] = ChatMessage(response.toString(), false)
            } catch (error: Exception) {
                messages[assistantIndex] = ChatMessage("Inference error: " + (error.message ?: "unknown"), false)
            } finally {
                if (response.isNotBlank()) memoryFor(activeChatId).append("assistant", response.toString())
                persistHistory()
                // The native KV snapshot is written after the generation flow returns to ModelReady.
                withContext(Dispatchers.IO) {
                    sessionStateFile.parentFile?.mkdirs()
                    engine.saveSession(
                        sessionStateFileFor(activeChatId).absolutePath,
                        sessionMetadataFileFor(activeChatId).absolutePath,
                        sessionFingerprint
                    )
                }
                adapter.notifyItemChanged(assistantIndex)
                sendButton.text = "Send"
                promptInput.isEnabled = true
                setStatus("$activeChatTitle • तैयार • Offline • Dhīr-2B", null)
                generationJob = null
            }
        }
    }

    private fun stopGeneration() {
        generationJob?.cancel()
        setStatus("Generation रोकी जा रही है…", null)
    }

    private fun addMessage(text: String, fromUser: Boolean) {
        messages.add(ChatMessage(text, fromUser))
        memoryFor(activeChatId).append(if (fromUser) "user" else "assistant", text)
        adapter.notifyItemInserted(messages.lastIndex)
        chatList.scrollToPosition(messages.lastIndex)
        persistHistory()
    }

    private fun historyKey(id: String) = "history_" + id

    private fun readHistory(id: String): List<ChatMessage> {
        return try {
            val json = JSONArray(getSharedPreferences(PREFS, MODE_PRIVATE).getString(historyKey(id), "[]"))
            buildList {
                for (index in 0 until json.length()) {
                    val item = json.getJSONObject(index)
                    add(ChatMessage(item.optString("text"), item.optBoolean("user")))
                }
            }
        } catch (_: Exception) { emptyList() }
    }

    private fun persistHistory() {
        val json = JSONArray()
        messages.takeLast(MAX_HISTORY).forEach { item ->
            json.put(JSONObject().put("text", item.text).put("user", item.fromUser))
        }
        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
            .putString(historyKey(activeChatId), json.toString())
            .putString(ACTIVE_CHAT_KEY, activeChatId)
            .putString(ACTIVE_TITLE_KEY, activeChatTitle)
            .apply()
        upsertSessionMetadata()
    }

    private fun readSessions(): List<ChatSession> {
        return try {
            val json = JSONArray(getSharedPreferences(PREFS, MODE_PRIVATE).getString(SESSIONS_KEY, "[]"))
            buildList {
                for (index in 0 until json.length()) {
                    val item = json.getJSONObject(index)
                    add(ChatSession(item.optString("id"), item.optString("title"), item.optLong("updated")))
                }
            }.sortedByDescending { it.updatedAt }
        } catch (_: Exception) { emptyList() }
    }

    private fun upsertSessionMetadata() {
        chatSessions.removeAll { it.id == activeChatId }
        chatSessions.add(ChatSession(activeChatId, activeChatTitle, System.currentTimeMillis()))
        val json = JSONArray()
        chatSessions.sortedByDescending { it.updatedAt }.take(40).forEach { session ->
            json.put(JSONObject().put("id", session.id).put("title", session.title).put("updated", session.updatedAt))
        }
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putString(SESSIONS_KEY, json.toString()).apply()
    }

    private fun sessionStateFileFor(id: String) = File(filesDir, "session/$id-kv-state.bin")
    private fun sessionMetadataFileFor(id: String) = File(filesDir, "session/$id-kv-metadata.bin")

    private fun startNewChat() {
        if (generationJob?.isActive == true) {
            setStatus("पहले चल रहा उत्तर रोकें", null)
            return
        }
        activeChatId = UUID.randomUUID().toString()
        activeChatTitle = "New chat"
        messages.clear()
        messages.add(ChatMessage("नमस्ते! मैं Dhīr-2B हूँ। आपकी नई offline चैट शुरू है।", false))
        adapter.notifyDataSetChanged()
        lifecycleScope.launch {
            try {
                inference?.resetConversation(systemPrompt)
                persistHistory()
                setStatus("$activeChatTitle • Offline • Dhīr-2B", null)
            } catch (error: Exception) {
                setStatus("नई चैट शुरू नहीं हुई: " + (error.message ?: "unknown"), null)
            }
        }
    }

    private fun switchChat(session: ChatSession) {
        if (generationJob?.isActive == true) {
            setStatus("पहले चल रहा उत्तर रोकें", null)
            return
        }
        activeChatId = session.id
        activeChatTitle = session.title
        messages.clear()
        messages.addAll(readHistory(activeChatId))
        adapter.notifyDataSetChanged()
        lifecycleScope.launch {
            try {
                val restored = inference?.restoreSession(
                    sessionStateFileFor(activeChatId).absolutePath,
                    sessionMetadataFileFor(activeChatId).absolutePath,
                    sessionFingerprint
                ) ?: false
                if (!restored) inference?.resetConversation(systemPrompt)
                setStatus("$activeChatTitle • " + if (restored) "Context restored • Offline" else "History loaded • Context reset • Offline", null)
            } catch (error: Exception) {
                setStatus("चैट खोलने में त्रुटि: " + (error.message ?: "unknown"), null)
            }
        }
    }

    private fun showMoreOptions() {
        val menu = PopupMenu(this, moreButton)
        menu.menu.add("Search this chat")
        menu.menu.add("Export conversation")
        menu.menu.add("Reasoning mode")
        menu.menu.add("Model information")
        menu.menu.add("Clear current chat")
        menu.setOnMenuItemClickListener { item ->
            when (item.title.toString()) {
                "Search this chat" -> searchCurrentChat()
                "Export conversation" -> exportCurrentChat()
                "Reasoning mode" -> showReasoningPicker()
                "Model information" -> showModelInformation()
                "Clear current chat" -> clearCurrentChat()
            }
            true
        }
        menu.show()
    }

    private fun showReasoningPicker() {
        val labels = arrayOf("Fast — एक generation pass", "Auto — प्रश्न के अनुसार 1–2 passes", "Deep — अधिकतम 3 passes")
        val selected = when (reasoningEffort) {
            TestTimeCompute.Effort.FAST -> 0
            TestTimeCompute.Effort.AUTO -> 1
            TestTimeCompute.Effort.DEEP -> 2
        }
        android.app.AlertDialog.Builder(this)
            .setTitle("Reasoning effort")
            .setSingleChoiceItems(labels, selected) { dialog, which ->
                reasoningEffort = when (which) {
                    0 -> TestTimeCompute.Effort.FAST
                    2 -> TestTimeCompute.Effort.DEEP
                    else -> TestTimeCompute.Effort.AUTO
                }
                reasoningModeButton.text = when (reasoningEffort) {
                    TestTimeCompute.Effort.FAST -> "Fast"
                    TestTimeCompute.Effort.AUTO -> "Auto"
                    TestTimeCompute.Effort.DEEP -> "Deep"
                }
                dialog.dismiss()
            }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun showModelInformation() {
        val info = "Dhīr-2B • मूल dense architecture\\n28 Transformer layers • 131,072-token vocabulary\\nQ4_K_M weights • CPU / offline inference\\nDisk-backed KV snapshots • 4K default context\\nReasoning mode: ${reasoningEffort.name}\\n\\nपहली बार model को app storage में copy किया जाता है। Live inference के समय KV cache RAM में रहता है।"
        android.app.AlertDialog.Builder(this)
            .setTitle("Model & device")
            .setMessage(info)
            .setPositiveButton("OK", null)
            .show()
    }

    private fun searchCurrentChat() {
        val queryInput = EditText(this).apply {
            hint = "इस conversation में खोजें"
            setSingleLine(true)
        }
        android.app.AlertDialog.Builder(this)
            .setTitle("Search messages")
            .setView(queryInput)
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Search") { _, _ ->
                val query = queryInput.text.toString().trim()
                if (query.isNotEmpty()) {
                    val found = messages.indexOfLast { it.text.contains(query, ignoreCase = true) }
                    if (found >= 0) chatList.smoothScrollToPosition(found)
                    else Toast.makeText(this, "कोई matching message नहीं मिला", Toast.LENGTH_SHORT).show()
                }
            }
            .show()
    }

    private fun exportCurrentChat() {
        val transcript = messages.joinToString("\\n\\n") { message ->
            (if (message.fromUser) "You" else "Dhīr") + ":\\n" + message.text
        }
        if (transcript.isBlank()) return
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, activeChatTitle)
            putExtra(Intent.EXTRA_TEXT, transcript)
        }
        startActivity(Intent.createChooser(intent, "Export Dhīr conversation"))
    }

    private fun showMessageActions(position: Int, message: ChatMessage) {
        val actions = mutableListOf("Copy", "Share")
        if (message.fromUser) actions.add("Edit prompt") else actions.add("Regenerate answer")
        android.app.AlertDialog.Builder(this)
            .setItems(actions.toTypedArray()) { _, which ->
                when (actions[which]) {
                    "Copy" -> {
                        val clipboard = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
                        clipboard.setPrimaryClip(ClipData.newPlainText("Dhīr message", message.text))
                        Toast.makeText(this, "Copied", Toast.LENGTH_SHORT).show()
                    }
                    "Share" -> {
                        val intent = Intent(Intent.ACTION_SEND).apply {
                            type = "text/plain"
                            putExtra(Intent.EXTRA_TEXT, message.text)
                        }
                        startActivity(Intent.createChooser(intent, "Share message"))
                    }
                    "Edit prompt" -> editPromptAt(position)
                    "Regenerate answer" -> regenerateFromLastUserMessage()
                }
            }
            .show()
    }

    private fun editPromptAt(position: Int) {
        if (position !in messages.indices || generationJob?.isActive == true) return
        val original = messages[position].text
        while (messages.size > position) messages.removeAt(messages.lastIndex)
        adapter.notifyDataSetChanged()
        persistHistory()
        promptInput.setText(original)
        promptInput.setSelection(promptInput.text.length)
        promptInput.requestFocus()
        setStatus("Prompt editable है। संशोधित करके Send दबाएँ।", null)
    }

    private fun regenerateFromLastUserMessage() {
        if (generationJob?.isActive == true) return
        val userIndex = messages.indexOfLast { it.fromUser }
        if (userIndex < 0) return
        val prompt = messages[userIndex].text
        while (messages.size > userIndex + 1) messages.removeAt(messages.lastIndex)
        adapter.notifyDataSetChanged()
        persistHistory()
        startGeneration(prompt, addUserMessage = false)
    }

    private fun showChatHistory() {
        val items = readSessions().sortedByDescending { it.updatedAt }
        if (items.isEmpty()) {
            android.app.AlertDialog.Builder(this)
                .setTitle("Chat history")
                .setMessage("अभी कोई saved chat नहीं है। ＋ दबाकर नई चैट शुरू करें।")
                .setPositiveButton("OK", null).show()
            return
        }
        android.app.AlertDialog.Builder(this)
            .setTitle("Saved chats")
            .setItems(items.map { it.title.ifBlank { "Untitled chat" } }.toTypedArray()) { _, which ->
                switchChat(items[which])
            }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun clearCurrentChat() {
        if (generationJob?.isActive == true) {
            setStatus("पहले चल रहा उत्तर रोकें", null)
            return
        }
        android.app.AlertDialog.Builder(this)
            .setTitle("Clear current chat?")
            .setMessage("इस चैट की messages और saved KV context साफ होंगे।")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Clear") { _, _ ->
                messages.clear()
                messages.add(ChatMessage("चैट साफ है। नया प्रश्न पूछें।", false))
                adapter.notifyDataSetChanged()
                getSharedPreferences(PREFS, MODE_PRIVATE).edit().remove(historyKey(activeChatId)).apply()
                memoryFor(activeChatId).clear()
                sessionStateFileFor(activeChatId).delete()
                sessionMetadataFileFor(activeChatId).delete()
                lifecycleScope.launch {
                    inference?.resetConversation(systemPrompt)
                    persistHistory()
                }
            }.show()
    }

    private fun showAttachOptions() {
        val options = arrayOf("Paste text", "Choose document", "Import dataset / local learning library")
        android.app.AlertDialog.Builder(this)
            .setTitle("Add to prompt")
            .setItems(options) { _, which ->
                if (which == 0) {
                    val input = EditText(this).apply { hint = "Text to add"; minLines = 3; setTextColor(Color.BLACK) }
                    android.app.AlertDialog.Builder(this).setTitle("Add context text").setView(input)
                        .setNegativeButton("Cancel", null)
                        .setPositiveButton("Add") { _, _ -> promptInput.append(input.text.toString()) }
                        .show()
                } else {
                    val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = if (which == 1) "text/*" else "*/*"
                        if (which == 2) putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("text/plain", "text/markdown", "application/json", "text/csv", "application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))
                    }
                    startActivityForResult(intent, if (which == 1) REQUEST_DOCUMENT else REQUEST_DATASET)
                }
            }.show()
    }

    private fun startVoiceInput() {
        try {
            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_PROMPT, "Dhīr से बोलकर पूछें")
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
            }
            startActivityForResult(intent, REQUEST_VOICE)
        } catch (_: Exception) {
            setStatus("इस फोन पर voice recognition उपलब्ध नहीं है।", null)
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK || data == null) return
        when (requestCode) {
            REQUEST_VOICE -> {
                val spoken = data.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
                if (!spoken.isNullOrBlank()) promptInput.setText(spoken)
            }
            REQUEST_DOCUMENT, REQUEST_DATASET -> {
                val uri = data.data ?: return
                lifecycleScope.launch {
                    try {
                        val name = contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
                            if (it.moveToFirst()) it.getString(0) else "document"
                        } ?: "document"
                        val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: byteArrayOf()
                        val mime = contentResolver.getType(uri) ?: "application/octet-stream"
                        val text = DatasetTextExtractor.extract(this@MainActivity, uri, mime, bytes)
                        if (requestCode == REQUEST_DATASET) {
                            val result = documentLearningStore.ingest(name, bytes, text)
                            lastDocumentLearningStatus = "Imported: " + result.documentId + " • " + result.characterCount + " chars"
                            setStatus("Document indexed • retrieval chat में • model weights unchanged", null)
                            Toast.makeText(this@MainActivity, "Document corpus में सुरक्षित। वास्तविक training अभी अलग चरण है।", Toast.LENGTH_LONG).show()
                        } else {
                            promptInput.append("\n\nDocument context (" + name + "):\n" + text.take(MAX_ATTACHMENT_CHARS))
                        }
                    } catch (error: Exception) {
                        setStatus("Document import error: " + (error.message ?: "unknown"), null)
                    }
                }
            }
            REQUEST_SCREEN_RECORD -> {
                val serviceIntent = Intent(this, DhirScreenRecordingService::class.java).apply {
                    putExtra(DhirScreenRecordingService.EXTRA_RESULT_CODE, resultCode)
                    putExtra(DhirScreenRecordingService.EXTRA_RESULT_DATA, data)
                }
                androidx.core.content.ContextCompat.startForegroundService(this, serviceIntent)
                setStatus("Screen recording service start requested.", null)
            }
        }
    }

    private fun smallButton(label: String, color: Int, action: () -> Unit) =
        MaterialButton(this).apply {
            text = label
            isAllCaps = false
            textSize = 16f
            cornerRadius = dp(18)
            insetTop = 0
            insetBottom = 0
            setTextColor(Color.rgb(241, 245, 249))
            backgroundTintList = android.content.res.ColorStateList.valueOf(color)
            setOnClickListener { action() }
        }

    data class ChatSession(val id: String, val title: String, val updatedAt: Long)

    private fun setStatus(message: String, progress: Int?) {
        runOnUiThread {
            statusView.text = message
            progressBar.visibility = if (progress == null) android.view.View.GONE else android.view.View.VISIBLE
            if (progress != null) {
                progressBar.isIndeterminate = progress < 0
                if (progress >= 0) progressBar.progress = progress
            }
        }
    }

    private fun rounded(color: Int, radiusDp: Int): GradientDrawable =
        GradientDrawable().apply {
            setColor(color)
            cornerRadius = dp(radiusDp).toFloat()
        }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    override fun onStop() {
        generationJob?.cancel()
        super.onStop()
    }

    override fun onDestroy() {
        inference?.destroy()
        super.onDestroy()
    }

    companion object {
        private const val MODEL_ASSET = "Dhir-2B-Q4_K_M.gguf"
        private const val MODEL_FILE = "Dhir-2B-Q4_K_M.gguf"
        private const val MODEL_SHA256 = "c3c36fe99e06fc768eac5a441359785188d6be621f5beb7b5b12a0b55a57dfeb"
        private const val MAX_NEW_TOKENS = 20_000
        private const val MAX_HISTORY = 80
        private const val MAX_ATTACHMENT_CHARS = 12000
        private const val REQUEST_VOICE = 1201
        private const val REQUEST_DOCUMENT = 1202
        private const val REQUEST_DATASET = 1203
        private const val REQUEST_SCREEN_RECORD = 1204
        private const val PREFS = "dhir_offline_chat"
        private const val ACTIVE_CHAT_KEY = "active_chat_id"
        private const val ACTIVE_TITLE_KEY = "active_chat_title"
        private const val SESSIONS_KEY = "sessions"
        private const val DEFAULT_SYSTEM_PROMPT =
            "You are Dhīr, a helpful multilingual assistant. Answer the user's actual question directly. " +
            "Use conversation history only when relevant. Do not repeat a previous answer when the user asks a new question. " +
            "If unsure, say so. Prefer accurate, direct answers and respond in the user's language. " +
            ReasoningProtocol.SYSTEM_ADDENDUM
    }
}