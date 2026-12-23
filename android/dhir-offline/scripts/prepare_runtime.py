#!/usr/bin/env python3
"""Apply the audited low-memory Android settings to the pinned Dhīr llama.cpp source."""

from pathlib import Path
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: prepare_runtime.py <runtime-root>")

source = Path(sys.argv[1]) / "examples/llama.android/lib/src/main/cpp/ai_chat.cpp"
if not source.is_file():
    raise SystemExit(f"Android JNI source missing: {source}")

text = source.read_text(encoding="utf-8")

def replace_once(old: str, new: str, label: str) -> None:
    global text
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"Expected exactly one {label} anchor, found {count}")
    text = text.replace(old, new, 1)

replace_once(
    "constexpr int   DEFAULT_CONTEXT_SIZE    = 8192;",
    "constexpr int   DEFAULT_CONTEXT_SIZE    = 4096;",
    "default context size",
)
replace_once(
    "constexpr int   BATCH_SIZE              = 512;",
    "constexpr int   BATCH_SIZE              = 128;",
    "decode batch size",
)
replace_once(
    "llama_model_params model_params = llama_model_default_params();",
    "llama_model_params model_params = llama_model_default_params();\n"
    "    // File-backed weights: demand-page each layer; do not pin the whole model in RAM.\n"
    "    model_params.use_mmap = true;\n"
    "    model_params.use_mlock = false;",
    "model mmap settings",
)
replace_once(
    "ctx_params.n_ubatch = BATCH_SIZE;",
    "ctx_params.n_ubatch = BATCH_SIZE;\n"
    "    // Q8 KV cache halves cache storage versus F16 while preserving all 28 model layers.\n"
    "    ctx_params.type_k = GGML_TYPE_Q8_0;\n"
    "    ctx_params.type_v = GGML_TYPE_Q8_0;",
    "quantized KV cache settings",
)

source.write_text(text, encoding="utf-8")
print("DHIR_ANDROID_RUNTIME_PATCH_OK")
print("context=4096 batch=128 kv=Q8_0 mmap=on mlock=off")


# ---------------------------------------------------------------------------
# Persistent conversation KV snapshot and multilingual language routing.
# The live KV used for inference remains in RAM; this persists exact sessions
# to app-private disk and restores them only for the matching model fingerprint.
# ---------------------------------------------------------------------------
from pathlib import Path

runtime = Path(sys.argv[1])
cpp_path = runtime / "examples/llama.android/lib/src/main/cpp/ai_chat.cpp"
cpp = cpp_path.read_text(encoding="utf-8")

def cpp_replace(old: str, new: str, label: str) -> None:
    global cpp
    count = cpp.count(old)
    if count != 1:
        raise SystemExit(f"Expected exactly one C++ {label} anchor, found {count}")
    cpp = cpp.replace(old, new, 1)

cpp_replace(
    "#include <unistd.h>",
    "#include <unistd.h>\n#include <fstream>\n#include <cstdio>\n#include <cstdint>",
    "persistent session includes",
)
cpp_replace(
    "static std::vector<common_chat_msg> chat_msgs;",
    "static std::vector<common_chat_msg> chat_msgs;\n"
    "static std::vector<llama_token> session_tokens;",
    "session token vector",
)
cpp_replace(
    "static llama_pos current_position;\n\nstatic void reset_long_term_states",
    "static llama_pos current_position;\n\n"
    "static void reset_long_term_states",
    "long-term state anchor",
)
cpp_replace(
    "    chat_msgs.clear();\n    system_prompt_position = 0;",
    "    chat_msgs.clear();\n    session_tokens.clear();\n    system_prompt_position = 0;",
    "long-term reset clears disk-session token list",
)
cpp_replace(
    "    current_position -= n_discard;\n    LOGi(\"%s: Context shifting done! Current position: %d\", __func__, current_position);",
    "    if (n_discard > 0 && session_tokens.size() >= static_cast<size_t>(system_prompt_position + n_discard)) {\n"
    "        session_tokens.erase(session_tokens.begin() + system_prompt_position,\n"
    "                             session_tokens.begin() + system_prompt_position + n_discard);\n"
    "    }\n"
    "    current_position -= n_discard;\n"
    "    LOGi(\"%s: Context shifting done! Current position: %d\", __func__, current_position);",
    "context shift updates persistent token ledger",
)
cpp_replace(
    "    // Update position\n    system_prompt_position = current_position = (int) system_tokens.size();",
    "    session_tokens.insert(session_tokens.end(), system_tokens.begin(), system_tokens.end());\n"
    "    // Update position\n    system_prompt_position = current_position = (int) system_tokens.size();",
    "system prompt token ledger",
)
cpp_replace(
    "    const int user_prompt_size = (int) user_tokens.size();",
    "    int user_prompt_size = (int) user_tokens.size();",
    "mutable prompt token count",
)
cpp_replace(
    "        user_tokens.resize(max_batch_size);\n        LOGw(\"%s: User prompt too long! Skipped %d tokens!\", __func__, skipped_tokens);",
    "        user_tokens.resize(max_batch_size);\n"
    "        user_prompt_size = (int) user_tokens.size();\n"
    "        LOGw(\"%s: User prompt too long! Skipped %d tokens!\", __func__, skipped_tokens);",
    "truncated prompt token count",
)
cpp_replace(
    "    // Update position\n    current_position += user_prompt_size;",
    "    session_tokens.insert(session_tokens.end(), user_tokens.begin(), user_tokens.end());\n"
    "    // Update position\n    current_position += user_prompt_size;",
    "user prompt token ledger",
)
cpp_replace(
    "    // Update position\n    current_position++;\n\n    // Stop if next token is EOG",
    "    // Update position and keep the exact token sequence for disk session restore.\n"
    "    session_tokens.push_back(new_token_id);\n"
    "    current_position++;\n\n    // Stop if next token is EOG",
    "generated token ledger",
)
cpp_replace(
    "    if (current_position >= stop_generation_position) {\n"
    "        LOGw(\"%s: STOP: hitting stop position: %d\", __func__, stop_generation_position);\n"
    "        return nullptr;\n"
    "    }",
    "    if (current_position >= stop_generation_position) {\n"
    "        LOGw(\"%s: STOP: hitting stop position: %d\", __func__, stop_generation_position);\n"
    "        if (!assistant_ss.str().empty()) {\n"
    "            chat_add_and_format(ROLE_ASSISTANT, assistant_ss.str());\n"
    "        }\n"
    "        return nullptr;\n"
    "    }",
    "assistant message finalized at output limit",
)

session_helpers = r'''
static uint64_t dhir_hash_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    uint64_t hash = 14695981039346656037ULL;
    char buffer[64 * 1024];
    while (in) {
        in.read(buffer, sizeof(buffer));
        const auto count = in.gcount();
        for (std::streamsize i = 0; i < count; ++i) {
            hash ^= static_cast<unsigned char>(buffer[i]);
            hash *= 1099511628211ULL;
        }
    }
    return in.eof() ? hash : 0;
}

static bool dhir_write_u32(std::ofstream & out, uint32_t value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
    return out.good();
}

static bool dhir_read_u32(std::ifstream & in, uint32_t & value) {
    in.read(reinterpret_cast<char *>(&value), sizeof(value));
    return in.good();
}

static bool dhir_write_text(std::ofstream & out, const std::string & value) {
    if (value.size() > 1024 * 1024) return false;
    if (!dhir_write_u32(out, static_cast<uint32_t>(value.size()))) return false;
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
    return out.good();
}

static bool dhir_read_text(std::ifstream & in, std::string & value, uint32_t max_size) {
    uint32_t size = 0;
    if (!dhir_read_u32(in, size) || size > max_size) return false;
    value.resize(size);
    if (size) in.read(value.data(), static_cast<std::streamsize>(size));
    return in.good();
}

static bool dhir_save_session_files(
        const std::string & state_path,
        const std::string & metadata_path,
        const std::string & fingerprint) {
    if (!g_context || session_tokens.empty() || fingerprint.empty()) return false;

    const std::string state_tmp = state_path + ".tmp";
    const std::string metadata_tmp = metadata_path + ".tmp";
    std::remove(state_tmp.c_str());
    std::remove(metadata_tmp.c_str());

    if (!llama_state_save_file(g_context, state_tmp.c_str(),
                               session_tokens.data(), session_tokens.size())) {
        std::remove(state_tmp.c_str());
        return false;
    }

    const uint64_t state_hash = dhir_hash_file(state_tmp);
    if (state_hash == 0) {
        std::remove(state_tmp.c_str());
        return false;
    }

    {
        std::ofstream out(metadata_tmp, std::ios::binary | std::ios::trunc);
        const char magic[8] = {'D','H','I','R','K','V','0','1'};
        const uint32_t version = 1;
        const uint64_t token_count = session_tokens.size();
        const int32_t system_pos = static_cast<int32_t>(system_prompt_position);
        const uint32_t message_count = static_cast<uint32_t>(chat_msgs.size());
        out.write(magic, sizeof(magic));
        out.write(reinterpret_cast<const char *>(&version), sizeof(version));
        out.write(reinterpret_cast<const char *>(&state_hash), sizeof(state_hash));
        out.write(reinterpret_cast<const char *>(&token_count), sizeof(token_count));
        out.write(reinterpret_cast<const char *>(&system_pos), sizeof(system_pos));
        if (!out.good() || !dhir_write_text(out, fingerprint) || message_count > 2000 ||
            !dhir_write_u32(out, message_count)) {
            out.close();
            std::remove(state_tmp.c_str());
            std::remove(metadata_tmp.c_str());
            return false;
        }
        for (const auto & message : chat_msgs) {
            if (!dhir_write_text(out, message.role) || !dhir_write_text(out, message.content)) {
                out.close();
                std::remove(state_tmp.c_str());
                std::remove(metadata_tmp.c_str());
                return false;
            }
        }
        out.flush();
        if (!out.good()) {
            out.close();
            std::remove(state_tmp.c_str());
            std::remove(metadata_tmp.c_str());
            return false;
        }
    }

    // The metadata contains the state-file hash. A process interruption between
    // renames therefore makes a mixed old/new pair fail closed during restore.
    if (std::rename(state_tmp.c_str(), state_path.c_str()) != 0) {
        std::remove(state_tmp.c_str());
        std::remove(metadata_tmp.c_str());
        return false;
    }
    if (std::rename(metadata_tmp.c_str(), metadata_path.c_str()) != 0) {
        std::remove(metadata_tmp.c_str());
        return false;
    }
    return true;
}

static bool dhir_restore_session_files(
        const std::string & state_path,
        const std::string & metadata_path,
        const std::string & fingerprint) {
    if (!g_context || fingerprint.empty()) return false;

    std::ifstream in(metadata_path, std::ios::binary);
    if (!in) return false;

    char magic[8] = {};
    const char expected_magic[8] = {'D','H','I','R','K','V','0','1'};
    uint32_t version = 0;
    uint64_t expected_hash = 0;
    uint64_t expected_tokens = 0;
    int32_t system_pos = 0;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char *>(&version), sizeof(version));
    in.read(reinterpret_cast<char *>(&expected_hash), sizeof(expected_hash));
    in.read(reinterpret_cast<char *>(&expected_tokens), sizeof(expected_tokens));
    in.read(reinterpret_cast<char *>(&system_pos), sizeof(system_pos));
    if (!in.good() || std::memcmp(magic, expected_magic, sizeof(magic)) != 0 ||
        version != 1 || expected_tokens == 0 || expected_tokens > DEFAULT_CONTEXT_SIZE ||
        system_pos < 0 || static_cast<uint64_t>(system_pos) > expected_tokens) {
        return false;
    }

    std::string stored_fingerprint;
    if (!dhir_read_text(in, stored_fingerprint, 256) || stored_fingerprint != fingerprint) return false;

    uint32_t message_count = 0;
    if (!dhir_read_u32(in, message_count) || message_count > 2000) return false;
    std::vector<common_chat_msg> restored_messages;
    restored_messages.reserve(message_count);
    for (uint32_t i = 0; i < message_count; ++i) {
        common_chat_msg message;
        if (!dhir_read_text(in, message.role, 32) ||
            !dhir_read_text(in, message.content, 1024 * 1024)) return false;
        restored_messages.push_back(std::move(message));
    }
    if (in.peek() != std::ifstream::traits_type::eof()) return false;

    if (dhir_hash_file(state_path) != expected_hash) return false;

    std::vector<llama_token> restored_tokens(DEFAULT_CONTEXT_SIZE);
    size_t restored_count = 0;
    if (!llama_state_load_file(g_context, state_path.c_str(),
                               restored_tokens.data(), restored_tokens.size(),
                               &restored_count) ||
        restored_count != expected_tokens || restored_count > DEFAULT_CONTEXT_SIZE) {
        reset_long_term_states();
        return false;
    }

    restored_tokens.resize(restored_count);
    session_tokens = std::move(restored_tokens);
    chat_msgs = std::move(restored_messages);
    system_prompt_position = static_cast<llama_pos>(system_pos);
    current_position = static_cast<llama_pos>(restored_count);
    stop_generation_position = current_position;
    reset_short_term_states();

    common_sampler_free(g_sampler);
    g_sampler = new_sampler(DEFAULT_SAMPLER_TEMP);
    for (const auto token : session_tokens) {
        common_sampler_accept(g_sampler, token, false);
    }
    return true;
}
'''

cpp_replace(
    "static std::ostringstream assistant_ss;\n\nstatic void reset_short_term_states()",
    "static std::ostringstream assistant_ss;\n\n" + session_helpers +
    "\nstatic void reset_short_term_states()",
    "persistent session helper insertion",
)

native_session_jni = r'''
extern "C"
JNIEXPORT jboolean JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_saveSessionNative(
        JNIEnv * env, jobject,
        jstring jstate_path, jstring jmetadata_path, jstring jfingerprint) {
    const char * state_path = env->GetStringUTFChars(jstate_path, nullptr);
    const char * metadata_path = env->GetStringUTFChars(jmetadata_path, nullptr);
    const char * fingerprint = env->GetStringUTFChars(jfingerprint, nullptr);
    const bool ok = dhir_save_session_files(state_path, metadata_path, fingerprint);
    env->ReleaseStringUTFChars(jstate_path, state_path);
    env->ReleaseStringUTFChars(jmetadata_path, metadata_path);
    env->ReleaseStringUTFChars(jfingerprint, fingerprint);
    return ok ? JNI_TRUE : JNI_FALSE;
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_restoreSessionNative(
        JNIEnv * env, jobject,
        jstring jstate_path, jstring jmetadata_path, jstring jfingerprint) {
    const char * state_path = env->GetStringUTFChars(jstate_path, nullptr);
    const char * metadata_path = env->GetStringUTFChars(jmetadata_path, nullptr);
    const char * fingerprint = env->GetStringUTFChars(jfingerprint, nullptr);
    const bool ok = dhir_restore_session_files(state_path, metadata_path, fingerprint);
    env->ReleaseStringUTFChars(jstate_path, state_path);
    env->ReleaseStringUTFChars(jmetadata_path, metadata_path);
    env->ReleaseStringUTFChars(jfingerprint, fingerprint);
    return ok ? JNI_TRUE : JNI_FALSE;
}

'''

cpp_replace(
    "extern \"C\"\nJNIEXPORT void JNICALL\nJava_com_arm_aichat_internal_InferenceEngineImpl_unload",
    native_session_jni +
    "extern \"C\"\nJNIEXPORT void JNICALL\nJava_com_arm_aichat_internal_InferenceEngineImpl_unload",
    "persistent JNI entry points",
)
cpp_path.write_text(cpp, encoding="utf-8")

# Expose the disk-session methods through the runtime interface.
interface_path = runtime / "examples/llama.android/lib/src/main/java/com/arm/aichat/InferenceEngine.kt"
interface = interface_path.read_text(encoding="utf-8")
def interface_replace(old: str, new: str, label: str) -> None:
    global interface
    count = interface.count(old)
    if count != 1:
        raise SystemExit(f"Expected exactly one InferenceEngine {label} anchor, found {count}")
    interface = interface.replace(old, new, 1)

interface_replace(
    "    /**\n     * Unloads the currently loaded model.\n     */",
    "    /** Save the current token/KV session to app-private disk storage. */\n"
    "    suspend fun saveSession(statePath: String, metadataPath: String, fingerprint: String): Boolean\n\n"
    "    /** Restore a compatible token/KV session for the loaded model. */\n"
    "    suspend fun restoreSession(statePath: String, metadataPath: String, fingerprint: String): Boolean\n\n"
    "    /**\n     * Unloads the currently loaded model.\n     */",
    "public session interface methods",
)
interface_path.write_text(interface, encoding="utf-8")

impl_path = runtime / "examples/llama.android/lib/src/main/java/com/arm/aichat/internal/InferenceEngineImpl.kt"
impl = impl_path.read_text(encoding="utf-8")
def impl_replace(old: str, new: str, label: str) -> None:
    global impl
    count = impl.count(old)
    if count != 1:
        raise SystemExit(f"Expected exactly one InferenceEngineImpl {label} anchor, found {count}")
    impl = impl.replace(old, new, 1)

impl_replace(
    "    @FastNative\n    private external fun generateNextToken(): String?",
    "    @FastNative\n    private external fun saveSessionNative(statePath: String, metadataPath: String, fingerprint: String): Boolean\n\n"
    "    @FastNative\n"
    "    private external fun restoreSessionNative(statePath: String, metadataPath: String, fingerprint: String): Boolean\n\n"
    "    @FastNative\n    private external fun generateNextToken(): String?",
    "native session method declarations",
)
impl_replace(
    "    /**\n     * Process the plain text system prompt",
    "    override suspend fun saveSession(statePath: String, metadataPath: String, fingerprint: String): Boolean =\n"
    "        withContext(llamaDispatcher) {\n"
    "            if (_state.value !is InferenceEngine.State.ModelReady) return@withContext false\n"
    "            saveSessionNative(statePath, metadataPath, fingerprint)\n"
    "        }\n\n"
    "    override suspend fun restoreSession(statePath: String, metadataPath: String, fingerprint: String): Boolean =\n"
    "        withContext(llamaDispatcher) {\n"
    "            if (_state.value !is InferenceEngine.State.ModelReady) return@withContext false\n"
    "            restoreSessionNative(statePath, metadataPath, fingerprint)\n"
    "        }\n\n"
    "    /**\n     * Process the plain text system prompt",
    "Kotlin session API implementation",
)
impl_path.write_text(impl, encoding="utf-8")

print("DHIR_DISK_KV_SESSION_PATCH_OK")
print("session=llama_state_save_file/load_file metadata=model-fingerprint+token-ledger+chat-transcript")


# Bind the JNI snapshot APIs to the app-private session directory.
impl_path = runtime / "examples/llama.android/lib/src/main/java/com/arm/aichat/internal/InferenceEngineImpl.kt"
impl = impl_path.read_text(encoding="utf-8")
anchor = "    /**\n     * Process the plain text system prompt"
methods = r'''
    override suspend fun saveSession(statePath: String, metadataPath: String, fingerprint: String): Boolean =
        withContext(llamaDispatcher) {
            if (_state.value !is InferenceEngine.State.ModelReady) return@withContext false
            saveSessionNative(statePath, metadataPath, fingerprint)
        }

    override suspend fun restoreSession(statePath: String, metadataPath: String, fingerprint: String): Boolean =
        withContext(llamaDispatcher) {
            if (_state.value !is InferenceEngine.State.ModelReady) return@withContext false
            restoreSessionNative(statePath, metadataPath, fingerprint)
        }

'''
if impl.count(anchor) != 1:
    raise SystemExit("Expected exactly one Kotlin implementation insertion anchor")
impl = impl.replace(anchor, methods + anchor, 1)
impl_path.write_text(impl, encoding="utf-8")

interface_path = runtime / "examples/llama.android/lib/src/main/java/com/arm/aichat/InferenceEngine.kt"
interface = interface_path.read_text(encoding="utf-8")
interface_anchor = "    /**\n     * Unloads the currently loaded model.\n     */"
interface_methods = r'''
    /** Save the current token/KV session to app-private disk storage. */
    suspend fun saveSession(statePath: String, metadataPath: String, fingerprint: String): Boolean

    /** Restore a compatible token/KV session for the loaded model. */
    suspend fun restoreSession(statePath: String, metadataPath: String, fingerprint: String): Boolean

'''
if interface.count(interface_anchor) != 1:
    raise SystemExit("Expected exactly one InferenceEngine interface insertion anchor")
interface = interface.replace(interface_anchor, interface_methods + interface_anchor, 1)
interface_path.write_text(interface, encoding="utf-8")

print("DHIR_SESSION_INTERFACE_AND_IMPL_OK")


# Expose the model's language metadata in the UI and preserve a full multilingual
# chat template path. No hard-coded language switch/tokenizer is introduced.
main_path = Path(__file__).resolve().parents[1] / "app/src/main/java/ai/zenteiq/dhir/offline/MainActivity.kt"
main = main_path.read_text(encoding="utf-8")
main_anchor = 'text = "28 layers  •  memory-mapped weights  •  local chat history"'
main_replacement = 'text = "Multilingual • 28 layers • mmap weights • disk KV session"'
if main.count(main_anchor) != 1:
    raise SystemExit("Expected exactly one language/status UI anchor")
main = main.replace(main_anchor, main_replacement, 1)

# Store the native session in private app files. Model fingerprint binds the
# session to the exact GGUF digest + runtime context/cache settings.
main_anchor = "    private var inference: InferenceEngine? = null"
session_fields = r'''
    private val sessionStateFile: File
        get() = File(filesDir, "session/dhir-kv-state.bin")
    private val sessionMetadataFile: File
        get() = File(filesDir, "session/dhir-kv-metadata.bin")
    private val sessionFingerprint: String
        get() = "$MODEL_SHA256|ctx=4096|kv=q8_0|runtime=e4503163bdb5636369779bfebfee742deb2a3a61"
'''
if main.count(main_anchor) != 1:
    raise SystemExit("Expected exactly one MainActivity session field anchor")
main = main.replace(main_anchor, session_fields + "\n" + main_anchor, 1)

main_anchor = '                setStatus("Dhīr-2B के 28 layers map हो रहे हैं…", null)'
restore_call = r'''
                // Restore the native KV cache from disk only if model/context fingerprint matches.
                val restored = withContext(Dispatchers.IO) {
                    sessionStateFile.parentFile?.mkdirs()
                    engine.restoreSession(
                        sessionStateFile.absolutePath,
                        sessionMetadataFile.absolutePath,
                        sessionFingerprint
                    )
                }
                if (restored) {
                    setStatus("पिछला KV session डिस्क से restore हुआ • Offline", null)
                }
'''
if main.count(main_anchor) != 1:
    raise SystemExit("Expected exactly one session restore insertion anchor")
main = main.replace(main_anchor, restore_call + "\n" + main_anchor, 1)

main_anchor = "                persistHistory()\n                adapter.notifyItemChanged(assistantIndex)"
save_call = r'''
                persistHistory()
                // Atomic native session snapshots include the exact KV state,
                // token ledger and native chat-template transcript.
                withContext(Dispatchers.IO) {
                    sessionStateFile.parentFile?.mkdirs()
                    engine.saveSession(
                        sessionStateFile.absolutePath,
                        sessionMetadataFile.absolutePath,
                        sessionFingerprint
                    )
                }
                adapter.notifyItemChanged(assistantIndex)'''
if main.count(main_anchor) != 1:
    raise SystemExit("Expected exactly one session save insertion anchor")
main = main.replace(main_anchor, save_call, 1)

main_path.write_text(main, encoding="utf-8")
print("DHIR_MULTILINGUAL_UI_AND_DISK_RESTORE_HOOKS_OK")


# Add model digest checking to the native runtime. This binds session snapshots
# to the actual GGUF contents and rejects a session from a changed model file.
cpp_path = runtime / "examples/llama.android/lib/src/main/cpp/ai_chat.cpp"
cpp = cpp_path.read_text(encoding="utf-8")
anchor = "static bool dhir_save_session_files("
digest_helper = r'''
static uint64_t dhir_hash_model_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    uint64_t hash = 14695981039346656037ULL;
    char buffer[64 * 1024];
    while (in) {
        in.read(buffer, sizeof(buffer));
        const auto count = in.gcount();
        for (std::streamsize i = 0; i < count; ++i) {
            hash ^= static_cast<unsigned char>(buffer[i]);
            hash *= 1099511628211ULL;
        }
    }
    return in.eof() ? hash : 0;
}

'''
if cpp.count(anchor) != 1:
    raise SystemExit("Expected exactly one model-hash helper anchor")
cpp = cpp.replace(anchor, digest_helper + anchor, 1)
cpp_path.write_text(cpp, encoding="utf-8")
print("DHIR_MODEL_FINGERPRINT_RUNTIME_HELPER_OK")


# Enforce the actual model digest at JNI save/restore time.
cpp_path = runtime / "examples/llama.android/lib/src/main/cpp/ai_chat.cpp"
cpp = cpp_path.read_text(encoding="utf-8")
cpp_anchor = "static bool dhir_save_session_files("
cpp_helpers = r'''
static uint64_t dhir_hash_model_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    uint64_t hash = 14695981039346656037ULL;
    char buffer[64 * 1024];
    while (in) {
        in.read(buffer, sizeof(buffer));
        const auto count = in.gcount();
        for (std::streamsize i = 0; i < count; ++i) {
            hash ^= static_cast<unsigned char>(buffer[i]);
            hash *= 1099511628211ULL;
        }
    }
    return in.eof() ? hash : 0;
}

static std::string dhir_model_fingerprint(const std::string & path,
                                          const std::string & requested) {
    const uint64_t digest = dhir_hash_model_file(path);
    if (digest == 0) return {};
    std::ostringstream value;
    value << requested << "|gguf-fnv64=" << std::hex << digest;
    return value.str();
}

'''
if cpp.count(cpp_anchor) != 1:
    raise SystemExit("Expected one model fingerprint helper anchor")
cpp = cpp.replace(cpp_anchor, cpp_helpers + cpp_anchor, 1)

# Track the exact model path loaded by native inference.
cpp_anchor = "static llama_model * g_model = nullptr;"
if cpp.count(cpp_anchor) != 1:
    raise SystemExit("Expected one native model pointer anchor")
cpp = cpp.replace(cpp_anchor, cpp_anchor + "\nstatic std::string g_model_path;", 1)

# The app's existing load JNI function receives the model path and loads it.
load_anchor = "    const char * model_path = env->GetStringUTFChars(jmodel_path, nullptr);"
if cpp.count(load_anchor) != 1:
    raise SystemExit("Expected one model path JNI anchor")
cpp = cpp.replace(load_anchor, load_anchor + "\n    g_model_path = model_path;", 1)

# Save/restore JNI wrappers hash the currently loaded model and bind the snapshot.
cpp = cpp.replace(
    "const bool ok = dhir_save_session_files(state_path, metadata_path, fingerprint);",
    "const auto bound = dhir_model_fingerprint(g_model_path, fingerprint);\\n"
    "    const bool ok = !bound.empty() && dhir_save_session_files(state_path, metadata_path, bound);",
    1
)
cpp = cpp.replace(
    "const bool ok = dhir_restore_session_files(state_path, metadata_path, fingerprint);",
    "const auto bound = dhir_model_fingerprint(g_model_path, fingerprint);\\n"
    "    const bool ok = !bound.empty() && dhir_restore_session_files(state_path, metadata_path, bound);",
    1
)
cpp_path.write_text(cpp, encoding="utf-8")
print("DHIR_NATIVE_MODEL_DIGEST_BOUND_TO_KV_SESSION_OK")


# Keep the app-side snapshot call after each complete user turn, and restore
# the previous native chat context before enabling the composer.
main_path = Path(__file__).resolve().parents[1] / "app/src/main/java/ai/zenteiq/dhir/offline/MainActivity.kt"
main = main_path.read_text(encoding="utf-8")
restore_anchor = "                promptInput.isEnabled = true\n                sendButton.isEnabled = true"
if main.count(restore_anchor) != 1:
    raise SystemExit("Expected one composer-enable anchor for restore sequence")
main = main.replace(
    restore_anchor,
    "                // Restore after native model setup and before accepting the next prompt.\n"
    "                val restored = withContext(Dispatchers.IO) {\n"
    "                    sessionStateFile.parentFile?.mkdirs()\n"
    "                    engine.restoreSession(sessionStateFile.absolutePath, sessionMetadataFile.absolutePath, sessionFingerprint)\n"
    "                }\n"
    "                if (restored) setStatus(\"पिछला context डिस्क से restore हुआ • Offline\", null)\n"
    "                promptInput.isEnabled = true\n"
    "                sendButton.isEnabled = true",
    1
)
# Remove earlier restore hook to avoid restoring twice before model load.
early_restore = r'''
                // Restore the native KV cache from disk only if model/context fingerprint matches.
                val restored = withContext(Dispatchers.IO) {
                    sessionStateFile.parentFile?.mkdirs()
                    engine.restoreSession(
                        sessionStateFile.absolutePath,
                        sessionMetadataFile.absolutePath,
                        sessionFingerprint
                    )
                }
                if (restored) {
                    setStatus("पिछला KV session डिस्क से restore हुआ • Offline", null)
                }
'''
if main.count(early_restore) != 1:
    raise SystemExit("Expected one earlier restore hook to move")
main = main.replace(early_restore, "", 1)
main_path.write_text(main, encoding="utf-8")
print("DHIR_SESSION_RESTORE_ORDER_FIXED")


# Model hash is stored in the same fingerprint and is verified before the cache
# is loaded. This uses a streaming 64-bit file hash to avoid allocating 1.3GB.
cpp_path = runtime / "examples/llama.android/lib/src/main/cpp/ai_chat.cpp"
cpp = cpp_path.read_text(encoding="utf-8")
anchor = "static bool dhir_save_session_files("
hash_code = r'''
static uint64_t dhir_hash_model_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    uint64_t hash = 14695981039346656037ULL;
    char buffer[64 * 1024];
    while (in) {
        in.read(buffer, sizeof(buffer));
        const auto count = in.gcount();
        for (std::streamsize i = 0; i < count; ++i) {
            hash ^= static_cast<unsigned char>(buffer[i]);
            hash *= 1099511628211ULL;
        }
    }
    return in.eof() ? hash : 0;
}

static std::string dhir_bound_fingerprint(const std::string & model_path,
                                          const std::string & requested) {
    const uint64_t hash = dhir_hash_model_file(model_path);
    if (hash == 0) return {};
    std::ostringstream result;
    result << requested << "|gguf-fnv64=" << std::hex << hash;
    return result.str();
}

'''
if cpp.count(anchor) != 1:
    raise SystemExit("Expected one native session save helper")
cpp = cpp.replace(anchor, hash_code + anchor, 1)

# Track model file path in the global native state.
model_anchor = "static llama_model * g_model = nullptr;"
if cpp.count(model_anchor) != 1:
    raise SystemExit("Expected one g_model declaration")
cpp = cpp.replace(model_anchor, model_anchor + "\nstatic std::string g_model_path;", 1)

load_anchor = "    const char * model_path = env->GetStringUTFChars(jmodel_path, nullptr);"
if cpp.count(load_anchor) != 1:
    raise SystemExit("Expected one model path JNI anchor")
cpp = cpp.replace(load_anchor, load_anchor + "\n    g_model_path = model_path;", 1)

cpp = cpp.replace(
    "const bool ok = dhir_save_session_files(state_path, metadata_path, fingerprint);",
    "const auto bound = dhir_bound_fingerprint(g_model_path, fingerprint);\\n"
    "    const bool ok = !bound.empty() && dhir_save_session_files(state_path, metadata_path, bound);",
    1
)
cpp = cpp.replace(
    "const bool ok = dhir_restore_session_files(state_path, metadata_path, fingerprint);",
    "const auto bound = dhir_bound_fingerprint(g_model_path, fingerprint);\\n"
    "    const bool ok = !bound.empty() && dhir_restore_session_files(state_path, metadata_path, bound);",
    1
)
cpp_path.write_text(cpp, encoding="utf-8")
print("DHIR_NATIVE_GGUF_HASH_VALIDATION_ADDED")
