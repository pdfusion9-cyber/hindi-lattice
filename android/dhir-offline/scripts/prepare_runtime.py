#!/usr/bin/env python3
"""Patch the pinned Dhīr Android runtime for low-memory inference and disk KV snapshots."""

from pathlib import Path
import sys


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{label}: expected one source anchor, found {count}")
    return text.replace(old, new, 1)


if len(sys.argv) != 2:
    raise SystemExit("usage: prepare_runtime.py <runtime-root>")

runtime = Path(sys.argv[1])
cpp_path = runtime / "examples/llama.android/lib/src/main/cpp/ai_chat.cpp"
interface_path = runtime / "examples/llama.android/lib/src/main/java/com/arm/aichat/InferenceEngine.kt"
impl_path = runtime / "examples/llama.android/lib/src/main/java/com/arm/aichat/internal/InferenceEngineImpl.kt"

for required in (cpp_path, interface_path, impl_path):
    if not required.is_file():
        raise SystemExit(f"Required Dhīr runtime source missing: {required}")

cpp = cpp_path.read_text(encoding="utf-8")
cpp = replace_once(cpp, "#include <unistd.h>", "#include <unistd.h>\n#include <fstream>\n#include <cstdio>\n#include <cstdint>", "session includes")
cpp = replace_once(cpp, "constexpr int   DEFAULT_CONTEXT_SIZE    = 8192;", "constexpr int   DEFAULT_CONTEXT_SIZE    = 4096;", "default context")
cpp = replace_once(cpp, "constexpr int   BATCH_SIZE              = 512;", "constexpr int   BATCH_SIZE              = 128;", "batch size")
cpp = replace_once(
    cpp,
    "static llama_model                      * g_model;",
    "static llama_model                      * g_model;\nstatic std::string                         g_model_path;",
    "model path tracking",
)
cpp = replace_once(
    cpp,
    "    llama_model_params model_params = llama_model_default_params();",
    "    llama_model_params model_params = llama_model_default_params();\n"
    "    // Force CPU execution so weights are demand-paged from the GGUF file, not copied to a device buffer.\n"
    "    // LLAMA_LOAD_MODE_MMAP maps file-backed tensor data; never choose an MLOCK mode.\n"
    "    model_params.n_gpu_layers = 0;\n"
    "    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;\n"
    "    model_params.lazy_mode = LLAMA_LAZY_MODE_OFF;",
    "mmap settings",
)
cpp = replace_once(
    cpp,
    "    const auto *model_path = env->GetStringUTFChars(jmodel_path, 0);",
    "    const auto *model_path = env->GetStringUTFChars(jmodel_path, 0);\n"
    "    g_model_path = model_path;",
    "loaded model path",
)
cpp = replace_once(
    cpp,
    "    ctx_params.n_ubatch = BATCH_SIZE;",
    "    ctx_params.n_ubatch = BATCH_SIZE;\n"
    "    // Keep KV cache smaller while retaining all dense Dhīr transformer layers.\n"
    "    ctx_params.type_k = GGML_TYPE_Q8_0;\n"
    "    ctx_params.type_v = GGML_TYPE_Q8_0;",
    "Q8 KV cache",
)

cpp = replace_once(
    cpp,
    "static llama_pos stop_generation_position;\n",
    "",
    "move stop-generation declaration",
)
cpp = replace_once(
    cpp,
    "static std::vector<common_chat_msg> chat_msgs;\nstatic llama_pos system_prompt_position;",
    "static std::vector<common_chat_msg> chat_msgs;\n"
    "static std::vector<llama_token> session_tokens;\n"
    "static llama_pos stop_generation_position;\n"
    "static bool g_last_generation_token_limited = false;\n"
    "static llama_pos system_prompt_position;",
    "session token ledger and generation boundary state",
)
cpp = replace_once(
    cpp,
    "    chat_msgs.clear();\n    system_prompt_position = 0;",
    "    chat_msgs.clear();\n    session_tokens.clear();\n    system_prompt_position = 0;",
    "reset token ledger",
)
cpp = replace_once(
    cpp,
    "    current_position -= n_discard;\n"
    "    LOGi(\"%s: Context shifting done! Current position: %d\", __func__, current_position);",
    "    if (n_discard > 0 && session_tokens.size() >= static_cast<size_t>(system_prompt_position + n_discard)) {\n"
    "        session_tokens.erase(session_tokens.begin() + system_prompt_position,\n"
    "                             session_tokens.begin() + system_prompt_position + n_discard);\n"
    "    }\n"
    "    current_position -= n_discard;\n"
    "    stop_generation_position -= n_discard;\n"
    "    LOGi(\"%s: Context shifting done! Current position: %d\", __func__, current_position);",
    "context shift ledger",
)
cpp = replace_once(
    cpp,
    "    system_prompt_position = current_position = (int) system_tokens.size();",
    "    session_tokens.insert(session_tokens.end(), system_tokens.begin(), system_tokens.end());\n"
    "    system_prompt_position = current_position = (int) system_tokens.size();",
    "system prompt ledger",
)
cpp = replace_once(
    cpp,
    "    const int user_prompt_size = (int) user_tokens.size();",
    "    g_last_generation_token_limited = false;\n"
    "    int user_prompt_size = (int) user_tokens.size();",
    "truncation-safe prompt count and reset generation reason",
)
cpp = replace_once(
    cpp,
    "        user_tokens.resize(max_batch_size);\n"
    "        LOGw(\"%s: User prompt too long! Skipped %d tokens!\", __func__, skipped_tokens);",
    "        user_tokens.resize(max_batch_size);\n"
    "        user_prompt_size = (int) user_tokens.size();\n"
    "        LOGw(\"%s: User prompt too long! Skipped %d tokens!\", __func__, skipped_tokens);",
    "truncation count correction",
)
cpp = replace_once(
    cpp,
    "    // Update position\n    current_position += user_prompt_size;\n"
    "    stop_generation_position = current_position + user_prompt_size + n_predict;",
    "    session_tokens.insert(session_tokens.end(), user_tokens.begin(), user_tokens.end());\n"
    "    // Update position\n    current_position += user_prompt_size;\n"
    "    stop_generation_position = current_position + n_predict;",
    "user token ledger and generation bound",
)
cpp = replace_once(
    cpp,
    "    // Update position\n    current_position++;\n\n    // Stop if next token is EOG",
    "    // Update position and append token to the exact resumable sequence.\n"
    "    session_tokens.push_back(new_token_id);\n"
    "    current_position++;\n\n    // Stop if next token is EOG",
    "generated token ledger",
)
cpp = replace_once(
    cpp,
    "        LOGw(\"%s: STOP: hitting stop position: %d\", __func__, stop_generation_position);\n"
    "        return nullptr;",
    "        LOGw(\"%s: STOP: hitting stop position: %d\", __func__, stop_generation_position);\n"
    "        g_last_generation_token_limited = true;\n"
    "        if (!assistant_ss.str().empty()) {\n"
    "            chat_add_and_format(ROLE_ASSISTANT, assistant_ss.str());\n"
    "        }\n"
    "        return nullptr;",
    "assistant finalize at generation bound",
)

session_code = r'''
static uint64_t dhir_file_hash(const std::string & path) {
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

static bool dhir_write_string(std::ofstream & out, const std::string & value) {
    if (value.size() > 1024 * 1024) return false;
    if (!dhir_write_u32(out, static_cast<uint32_t>(value.size()))) return false;
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
    return out.good();
}

static bool dhir_read_string(std::ifstream & in, std::string & value, uint32_t limit) {
    uint32_t length = 0;
    if (!dhir_read_u32(in, length) || length > limit) return false;
    value.resize(length);
    if (length) in.read(value.data(), static_cast<std::streamsize>(length));
    return in.good();
}

static bool dhir_save_session(const std::string & state_path,
                              const std::string & metadata_path,
                              const std::string & fingerprint) {
    if (!g_context || session_tokens.empty() || fingerprint.empty() ||
        session_tokens.size() > DEFAULT_CONTEXT_SIZE) return false;

    const std::string state_tmp = state_path + ".tmp";
    const std::string metadata_tmp = metadata_path + ".tmp";
    std::remove(state_tmp.c_str());
    std::remove(metadata_tmp.c_str());

    if (!llama_state_save_file(g_context, state_tmp.c_str(),
                               session_tokens.data(), session_tokens.size())) {
        std::remove(state_tmp.c_str());
        return false;
    }
    const uint64_t state_hash = dhir_file_hash(state_tmp);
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
        out.write(magic, sizeof(magic));
        out.write(reinterpret_cast<const char *>(&version), sizeof(version));
        out.write(reinterpret_cast<const char *>(&state_hash), sizeof(state_hash));
        out.write(reinterpret_cast<const char *>(&token_count), sizeof(token_count));
        out.write(reinterpret_cast<const char *>(&system_pos), sizeof(system_pos));
        if (!out.good() || !dhir_write_string(out, fingerprint) ||
            !dhir_write_u32(out, static_cast<uint32_t>(chat_msgs.size()))) {
            out.close();
            std::remove(state_tmp.c_str());
            std::remove(metadata_tmp.c_str());
            return false;
        }
        for (const auto & message : chat_msgs) {
            if (!dhir_write_string(out, message.role) ||
                !dhir_write_string(out, message.content)) {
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

    if (std::rename(state_tmp.c_str(), state_path.c_str()) != 0) {
        std::remove(state_tmp.c_str());
        std::remove(metadata_tmp.c_str());
        return false;
    }
    // Metadata is renamed last; a power loss between renames is detected by hash.
    if (std::rename(metadata_tmp.c_str(), metadata_path.c_str()) != 0) {
        std::remove(metadata_tmp.c_str());
        return false;
    }
    return true;
}

static bool dhir_restore_session(const std::string & state_path,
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
        version != 1 || expected_tokens == 0 ||
        expected_tokens > DEFAULT_CONTEXT_SIZE || system_pos < 0 ||
        static_cast<uint64_t>(system_pos) > expected_tokens) return false;

    std::string stored_fingerprint;
    if (!dhir_read_string(in, stored_fingerprint, 1024) ||
        stored_fingerprint != fingerprint) return false;

    uint32_t message_count = 0;
    if (!dhir_read_u32(in, message_count) || message_count > 2000) return false;
    std::vector<common_chat_msg> restored_messages;
    restored_messages.reserve(message_count);
    for (uint32_t i = 0; i < message_count; ++i) {
        common_chat_msg message;
        if (!dhir_read_string(in, message.role, 32) ||
            !dhir_read_string(in, message.content, 1024 * 1024)) return false;
        restored_messages.push_back(std::move(message));
    }
    if (in.peek() != std::ifstream::traits_type::eof()) return false;
    if (dhir_file_hash(state_path) != expected_hash) return false;

    // A session switch must not inherit KV slots from the currently open chat.
    llama_memory_clear(llama_get_memory(g_context), false);
    std::vector<llama_token> restored_tokens(DEFAULT_CONTEXT_SIZE);
    size_t token_count = 0;
    if (!llama_state_load_file(g_context, state_path.c_str(),
                               restored_tokens.data(), restored_tokens.size(),
                               &token_count) ||
        token_count != expected_tokens || token_count > DEFAULT_CONTEXT_SIZE) {
        reset_long_term_states();
        return false;
    }

    restored_tokens.resize(token_count);
    session_tokens = std::move(restored_tokens);
    chat_msgs = std::move(restored_messages);
    system_prompt_position = static_cast<llama_pos>(system_pos);
    current_position = static_cast<llama_pos>(token_count);
    stop_generation_position = current_position;
    reset_short_term_states();

    common_sampler_free(g_sampler);
    g_sampler = new_sampler(DEFAULT_SAMPLER_TEMP);
    for (const auto token : session_tokens) common_sampler_accept(g_sampler, token, false);
    return true;
}
'''
cpp = replace_once(
    cpp,
    "static void reset_short_term_states() {\n"
    "    stop_generation_position = 0;\n"
    "    cached_token_chars.clear();\n"
    "    assistant_ss.str(\"\");\n"
    "}\n",
    "static void reset_short_term_states() {\n"
    "    stop_generation_position = 0;\n"
    "    cached_token_chars.clear();\n"
    "    assistant_ss.str(\"\");\n"
    "}\n\n" + session_code + "\n",
    "native session implementation insertion",
)

jni_code = r'''
extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_resetConversationNative(
        JNIEnv * env, jobject,
        jstring jsystem_prompt) {
    // Reuse the normal system-prompt path; it clears chat_msgs, token ledger,
    // assistant buffers and KV state before adding the new system message.
    return Java_com_arm_aichat_internal_InferenceEngineImpl_processSystemPrompt(
            env, nullptr, jsystem_prompt);
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_saveSessionNative(
        JNIEnv * env, jobject,
        jstring jstate_path, jstring jmetadata_path, jstring jfingerprint) {
    const char * state_path = env->GetStringUTFChars(jstate_path, nullptr);
    const char * metadata_path = env->GetStringUTFChars(jmetadata_path, nullptr);
    const char * fingerprint = env->GetStringUTFChars(jfingerprint, nullptr);
    const bool ok = dhir_save_session(state_path, metadata_path, fingerprint);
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
    const bool ok = dhir_restore_session(state_path, metadata_path, fingerprint);
    env->ReleaseStringUTFChars(jstate_path, state_path);
    env->ReleaseStringUTFChars(jmetadata_path, metadata_path);
    env->ReleaseStringUTFChars(jfingerprint, fingerprint);
    return ok ? JNI_TRUE : JNI_FALSE;
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_lastGenerationHitTokenLimitNative(
        JNIEnv *, jobject) {
    return g_last_generation_token_limited ? JNI_TRUE : JNI_FALSE;
}

'''
cpp = replace_once(
    cpp,
    'extern "C"\\nJNIEXPORT void JNICALL\\nJava_com_arm_aichat_internal_InferenceEngineImpl_unload(JNIEnv * /*unused*/, jobject /*unused*/) {',
    jni_code + 'extern "C"\\nJNIEXPORT void JNICALL\\nJava_com_arm_aichat_internal_InferenceEngineImpl_unload(JNIEnv * /*unused*/, jobject /*unused*/) {',
    "session JNI exports",
)
cpp_path.write_text(cpp, encoding="utf-8")

interface = interface_path.read_text(encoding="utf-8")
interface = replace_once(
    interface,
    "    /**\n     * Unloads the currently loaded model.\n     */",
    "    /** Reset native KV/chat state and start a fresh conversation with a system prompt. */\n"
    "    suspend fun resetConversation(systemPrompt: String)\n\n"
    "    /** True when the latest generation stopped at its 20K token-unit boundary. */\n"
    "    suspend fun lastGenerationHitTokenLimit(): Boolean\n\n"
    "    /** Persist the current token/KV state and conversation to private storage. */\n"
    "    suspend fun saveSession(statePath: String, metadataPath: String, fingerprint: String): Boolean\n\n"
    "    /** Restore a matching token/KV state and conversation after loading the model. */\n"
    "    suspend fun restoreSession(statePath: String, metadataPath: String, fingerprint: String): Boolean\n\n"
    "    /**\n     * Unloads the currently loaded model.\n     */",
    "InferenceEngine session API",
)
interface_path.write_text(interface, encoding="utf-8")

impl = impl_path.read_text(encoding="utf-8")
impl = replace_once(
    impl,
    "    @FastNative\n    private external fun generateNextToken(): String?",
    "    @FastNative\n"
    "    private external fun resetConversationNative(systemPrompt: String): Int\n\n"
    "    @FastNative\n"
    "    private external fun lastGenerationHitTokenLimitNative(): Boolean\n\n"
    "    @FastNative\n"
    "    private external fun saveSessionNative(statePath: String, metadataPath: String, fingerprint: String): Boolean\n\n"
    "    @FastNative\n"
    "    private external fun restoreSessionNative(statePath: String, metadataPath: String, fingerprint: String): Boolean\n\n"
    "    @FastNative\n    private external fun generateNextToken(): String?",
    "JNI declarations",
)
impl = replace_once(
    impl,
    "    /**\n     * Process the plain text system prompt",
    "    override suspend fun resetConversation(systemPrompt: String) =\n"
    "        withContext(llamaDispatcher) {\n"
    "            require(systemPrompt.isNotBlank()) { \"System prompt must not be blank\" }\n"
    "            check(_state.value is InferenceEngine.State.ModelReady) { \"Cannot reset conversation while the model is busy\" }\n"
    "            _state.value = InferenceEngine.State.ProcessingSystemPrompt\n"
    "            val result = resetConversationNative(systemPrompt)\n"
    "            if (result != 0) {\n"
    "                val error = RuntimeException(\"Failed to reset conversation: $result\")\n"
    "                _state.value = InferenceEngine.State.Error(error)\n"
    "                throw error\n"
    "            }\n"
    "            _state.value = InferenceEngine.State.ModelReady\n"
    "        }\n\n"
    "    override suspend fun lastGenerationHitTokenLimit(): Boolean =\n"
    "        withContext(llamaDispatcher) {\n"
    "            check(_state.value is InferenceEngine.State.ModelReady) { \"Cannot inspect generation result while the model is busy\" }\n"
    "            lastGenerationHitTokenLimitNative()\n"
    "        }\n\n"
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

print("DHIR_ANDROID_RUNTIME_PATCH_OK")
print("mmap=on mlock=off context=4096 batch=128 kv=Q8_0 disk_session=checksummed fingerprinted")
