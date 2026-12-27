// Zero-dependency GGUF v2/v3 binary header parser.
// Pure C++20 standard library; no platform-specific headers.

#include "notedream/gguf_inspector.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace notedream {
namespace {

// ---- GGUF on-disk value types (gguf-spec v3) -------------------------------
enum GgufType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

// ---- Bounds-checked little-endian cursor -----------------------------------
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size), pos_(0) {}

    bool ok() const { return pos_ <= size_ && pos_ <= size_; }

    bool read_u8(uint8_t& out) {
        if (pos_ + 1 > size_) return false;
        out = base_[pos_++];
        return true;
    }
    bool read_u16(uint16_t& out) {
        if (pos_ + 2 > size_) return false;
        out = static_cast<uint16_t>(base_[pos_]) |
              static_cast<uint16_t>(base_[pos_ + 1] << 8);
        pos_ += 2;
        return true;
    }
    bool read_u32(uint32_t& out) {
        if (pos_ + 4 > size_) return false;
        out = static_cast<uint32_t>(base_[pos_]) |
              (static_cast<uint32_t>(base_[pos_ + 1]) << 8) |
              (static_cast<uint32_t>(base_[pos_ + 2]) << 16) |
              (static_cast<uint32_t>(base_[pos_ + 3]) << 24);
        pos_ += 4;
        return true;
    }
    bool read_u64(uint64_t& out) {
        if (pos_ + 8 > size_) return false;
        uint64_t v = 0;
        for (int i = 7; i >= 0; --i)
            v = (v << 8) | static_cast<uint64_t>(base_[pos_ + i]);
        out = v;
        pos_ += 8;
        return true;
    }
    bool read_f32(float& out) {
        uint32_t bits = 0;
        if (!read_u32(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
    bool read_f64(double& out) {
        uint64_t bits = 0;
        if (!read_u64(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
    // Reads a GGUF string: u64 length followed by that many bytes (no NUL).
    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read_u64(len)) return false;
        if (len > size_ - pos_) return false;
        out.assign(reinterpret_cast<const char*>(base_ + pos_),
                   static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return true;
    }
    uint32_t type_at() const {
        // Peek the type byte without consuming (used for array element types).
        if (pos_ >= size_) return 0xFFFFFFFFu;
        return base_[pos_];
    }
    void skip(size_t n) { pos_ += n; }
    size_t pos() const { return pos_; }
    size_t size() const { return size_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_;
};

// ---- Value variants extracted from metadata KV pairs -----------------------
struct GgufValue {
    enum Kind { None, U8, I8, U16, I16, U32, I32, U64, I64, F32, F64, Bool, Str, Array } kind = None;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string s;
    std::vector<GgufValue> arr;

    uint64_t as_u64() const {
        switch (kind) {
            case U8:  return u;
            case U16: return u;
            case U32: return u;
            case U64: return u;
            case I8:  return static_cast<uint64_t>(i);
            case I16: return static_cast<uint64_t>(i);
            case I32: return static_cast<uint64_t>(i);
            case I64: return static_cast<uint64_t>(i);
            case Bool: return b ? 1 : 0;
            default:  return 0;
        }
    }
    double as_f64() const {
        switch (kind) {
            case F32: return f;
            case F64: return f;
            default:  return static_cast<double>(as_u64());
        }
    }
};

// Reads one GGUF value of the given type from the cursor.
bool read_value(Cursor& cur, uint32_t type, GgufValue& out) {
    switch (type) {
        case GGUF_TYPE_UINT8:  { uint8_t v = 0;  if (!cur.read_u8(v)) return false;  out.kind = GgufValue::U8;  out.u = v; return true; }
        case GGUF_TYPE_INT8:   { uint8_t v = 0;  if (!cur.read_u8(v)) return false;  out.kind = GgufValue::I8;  out.i = static_cast<int8_t>(v); return true; }
        case GGUF_TYPE_UINT16: { uint16_t v = 0; if (!cur.read_u16(v)) return false; out.kind = GgufValue::U16; out.u = v; return true; }
        case GGUF_TYPE_INT16:  { uint16_t v = 0; if (!cur.read_u16(v)) return false; out.kind = GgufValue::I16; out.i = static_cast<int16_t>(v); return true; }
        case GGUF_TYPE_UINT32: { uint32_t v = 0; if (!cur.read_u32(v)) return false; out.kind = GgufValue::U32; out.u = v; return true; }
        case GGUF_TYPE_INT32:  { uint32_t v = 0; if (!cur.read_u32(v)) return false; out.kind = GgufValue::I32; out.i = static_cast<int32_t>(v); return true; }
        case GGUF_TYPE_UINT64: { uint64_t v = 0; if (!cur.read_u64(v)) return false; out.kind = GgufValue::U64; out.u = v; return true; }
        case GGUF_TYPE_INT64:  { uint64_t v = 0; if (!cur.read_u64(v)) return false; out.kind = GgufValue::I64; out.i = static_cast<int64_t>(v); return true; }
        case GGUF_TYPE_FLOAT32:{ float v = 0.f;  if (!cur.read_f32(v)) return false; out.kind = GgufValue::F32; out.f = v; return true; }
        case GGUF_TYPE_FLOAT64:{ double v = 0.0; if (!cur.read_f64(v)) return false; out.kind = GgufValue::F64; out.f = v; return true; }
        case GGUF_TYPE_BOOL:   { uint8_t v = 0;  if (!cur.read_u8(v)) return false;  out.kind = GgufValue::Bool; out.b = v != 0; return true; }
        case GGUF_TYPE_STRING: { out.kind = GgufValue::Str; return cur.read_string(out.s); }
        case GGUF_TYPE_ARRAY: {
            uint32_t elem_type = 0;
            uint64_t len = 0;
            if (!cur.read_u32(elem_type)) return false;
            if (!cur.read_u64(len)) return false;
            out.kind = GgufValue::Array;
            out.arr.resize(static_cast<size_t>(len));
            for (uint64_t k = 0; k < len; ++k) {
                if (!read_value(cur, elem_type, out.arr[static_cast<size_t>(k)]))
                    return false;
            }
            return true;
        }
        default:
            return false; // Unknown type: treat as parse failure (safe stop).
    }
}

// Maps general.file_type (GGML quantization enum) to a human-readable label.
std::string quant_type_string(uint32_t file_type) {
    switch (file_type) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 7:  return "Q8_0";
        case 8:  return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_S";
        case 24: return "IQ4_XS";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_XXS";
        case 27: return "IQ1_S";
        case 28: return "IQ4_K";
        case 29: return "IQ5_K";
        case 30: return "IQ6_K";
        case 31: return "BF16";
        default:
            if (file_type == 6) return "F16";
            return "Q" + std::to_string(file_type);
    }
}

// Fetches an integer metadata value by exact key; returns false if absent.
bool get_u64(const std::vector<std::pair<std::string, GgufValue>>& kv,
             const std::string& key, uint64_t& out) {
    for (const auto& [k, v] : kv) {
        if (k == key) { out = v.as_u64(); return true; }
    }
    return false;
}

// Fetches a string metadata value by exact key.
bool get_str(const std::vector<std::pair<std::string, GgufValue>>& kv,
             const std::string& key, std::string& out) {
    for (const auto& [k, v] : kv) {
        if (k == key && v.kind == GgufValue::Str) { out = v.s; return true; }
    }
    return false;
}

// Core parser: works on an in-memory buffer.
std::optional<ModelMetadata> parse_gguf(const uint8_t* data, size_t size,
                                        const std::string& path_for_meta,
                                        std::string* error_out,
                                        uint64_t total_file_size = 0) {
    auto fail = [&](const std::string& msg) -> std::optional<ModelMetadata> {
        if (error_out) *error_out = msg;
        return std::nullopt;
    };

    if (size < 24) return fail("GGUF: buffer too small for header");

    Cursor cur(data, size);

    // Magic "GGUF"
    char magic[4];
    for (int i = 0; i < 4; ++i)
        if (!cur.read_u8(reinterpret_cast<uint8_t&>(magic[i])))
            return fail("GGUF: truncated magic");
    if (std::memcmp(magic, "GGUF", 4) != 0)
        return fail("GGUF: bad magic (expected \"GGUF\")");

    // Version (u32)
    uint32_t version = 0;
    if (!cur.read_u32(version)) return fail("GGUF: truncated version");
    if (version != 2 && version != 3)
        return fail("GGUF: unsupported version " + std::to_string(version) +
                    " (expected 2 or 3)");

    // Tensor count and metadata KV count
    uint64_t tensor_count = 0, kv_count = 0;
    if (!cur.read_u64(tensor_count)) return fail("GGUF: truncated tensor_count");
    if (!cur.read_u64(kv_count)) return fail("GGUF: truncated metadata_kv_count");

    // Metadata KV pairs
    std::vector<std::pair<std::string, GgufValue>> kv;
    kv.reserve(static_cast<size_t>(std::min<uint64_t>(kv_count, 4096)));
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!cur.read_string(key)) return fail("GGUF: truncated metadata key");
        uint32_t type = 0;
        if (!cur.read_u32(type)) return fail("GGUF: truncated metadata value type");
        GgufValue val;
        if (!read_value(cur, type, val))
            return fail("GGUF: failed to parse metadata value for key \"" + key + "\"");
        kv.emplace_back(std::move(key), std::move(val));
    }

    // Required general fields
    std::string arch, name;
    uint64_t file_type = 0;
    if (!get_str(kv, "general.architecture", arch))
        return fail("GGUF: missing general.architecture");
    get_str(kv, "general.name", name);
    if (!get_u64(kv, "general.file_type", file_type))
        file_type = 0; // Absent file type: treat as F32 baseline.

    // Architecture-scoped fields (prefix is e.g. "llama")
    const std::string p = arch + ".";
    uint64_t n_layers = 0, n_heads = 0, n_kv_heads = 0, n_embd = 0, ctx = 0;
    get_u64(kv, p + "block_count", n_layers);
    get_u64(kv, p + "embedding_length", n_embd);
    get_u64(kv, p + "context_length", ctx);
    const bool has_heads = get_u64(kv, p + "attention.head_count", n_heads);
    if (!has_heads || n_heads == 0) n_heads = 1; // Safe default.
    if (!get_u64(kv, p + "attention.head_count_kv", n_kv_heads) || n_kv_heads == 0)
        n_kv_heads = n_heads; // Default: GQA off, kv heads == heads.

    // Parameter count estimate from on-disk size and quant bytes-per-param.
    double bytes_per_param = 4.0;
    const std::string q = quant_type_string(static_cast<uint32_t>(file_type));
    if (q == "Q4_0") bytes_per_param = 0.62;
    else if (q == "Q4_1" || q == "Q4_K_S" || q == "Q4_K_M") bytes_per_param = 0.64;
    else if (q == "Q5_0" || q == "Q5_1" || q == "Q5_K_S" || q == "Q5_K_M") bytes_per_param = 0.72;
    else if (q == "Q6_K") bytes_per_param = 0.84;
    else if (q == "Q8_0" || q == "Q8_1") bytes_per_param = 1.07;
    else if (q == "F16" || q == "BF16") bytes_per_param = 2.0;
    else if (q == "F32") bytes_per_param = 4.0;
    const uint64_t effective_size = total_file_size > 0 ? total_file_size : static_cast<uint64_t>(size);
    const uint64_t param_count = bytes_per_param > 0.0
                                     ? static_cast<uint64_t>(static_cast<double>(effective_size) / bytes_per_param)
                                     : 0ULL;

    // KV cache bytes per token (F16 baseline): n_layers * n_kv_heads * (key_dim + val_dim) * 2 bytes.
    // Architectures like Gemma-3 specify attention.key_length / value_length != n_embd / n_heads.
    const uint64_t fallback_head_dim = (n_heads > 0) ? (n_embd / n_heads) : 0ULL;
    uint64_t key_dim = 0;
    if (!get_u64(kv, p + "attention.key_length", key_dim) || key_dim == 0) {
        key_dim = fallback_head_dim;
    }
    uint64_t val_dim = 0;
    if (!get_u64(kv, p + "attention.value_length", val_dim) || val_dim == 0) {
        val_dim = key_dim;
    }
    const uint64_t kv_per_token =
        n_layers * n_kv_heads * (key_dim + val_dim) * 2ULL;

    ModelMetadata md;
    md.path = path_for_meta;
    md.name = name.empty() ? arch : name;
    md.arch = arch;
    md.quant_type = q;
    md.param_count = param_count;
    md.n_layers = n_layers;
    md.n_heads = n_heads;
    md.n_kv_heads = n_kv_heads;
    md.n_embd = n_embd;
    md.context_length = ctx;
    md.file_size_bytes = effective_size;
    md.kv_cache_bytes_per_token = kv_per_token;
    md.estimated_ram_bytes = estimate_model_ram_bytes(md, 4096u, KvCacheQuant::F16);
    return md;
}

} // namespace

std::optional<ModelMetadata> inspect_gguf_file(const std::string& path,
                                               std::string* error_out) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec) {
        if (error_out) *error_out = "GGUF: cannot stat file: " + path;
        return std::nullopt;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error_out) *error_out = "GGUF: cannot open file: " + path;
        return std::nullopt;
    }
    // Metadata KV pairs live at the front of the file (typically < 8 MB even
    // for 150K-token vocabularies). Avoid allocating/reading gigabytes of weights.
    const uint64_t caps[] = {
        16ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        256ULL * 1024ULL * 1024ULL,
    };
    std::vector<uint8_t> buf;
    std::string last_err;
    for (uint64_t cap : caps) {
        const size_t to_read = static_cast<size_t>(std::min<uint64_t>(sz, cap));
        if (to_read > buf.size()) {
            const size_t prev = buf.size();
            buf.resize(to_read);
            in.read(reinterpret_cast<char*>(buf.data() + prev),
                    static_cast<std::streamsize>(to_read - prev));
            const auto got = static_cast<size_t>(in.gcount());
            if (got != to_read - prev) {
                if (error_out) *error_out = "GGUF: short read on " + path;
                return std::nullopt;
            }
        }
        auto md = parse_gguf(buf.data(), buf.size(), path, &last_err, static_cast<uint64_t>(sz));
        if (md) {
            return md;
        }
        const bool truncated = last_err.find("truncated") != std::string::npos ||
                               last_err.find("failed to parse metadata value") != std::string::npos;
        if (!truncated || to_read >= static_cast<size_t>(sz)) {
            break;
        }
    }
    if (error_out) *error_out = last_err;
    return std::nullopt;
}

std::optional<ModelMetadata> inspect_gguf_bytes(const uint8_t* data,
                                                size_t size,
                                                std::string* error_out) {
    if (!data && size > 0) {
        if (error_out) *error_out = "GGUF: null data pointer";
        return std::nullopt;
    }
    return parse_gguf(data, size, std::string(), error_out);
}

std::uint64_t estimate_model_ram_bytes(const ModelMetadata& meta,
                                       std::uint32_t context_size,
                                       KvCacheQuant kv_quant) {
    constexpr std::uint64_t kDefaultEstimatedContext = 4096ULL;
    constexpr std::uint64_t kRuntimeOverhead = 256ULL * 1024ULL * 1024ULL;
    const std::uint64_t requested_ctx =
        context_size > 0 ? static_cast<std::uint64_t>(context_size) : kDefaultEstimatedContext;
    const std::uint64_t effective_ctx =
        meta.context_length > 0
            ? std::min<std::uint64_t>(requested_ctx, static_cast<std::uint64_t>(meta.context_length))
            : requested_ctx;

    const std::uint64_t f16_kv_bytes = meta.kv_cache_bytes_per_token * effective_ctx;
    std::uint64_t kv_bytes = f16_kv_bytes;
    switch (kv_quant) {
        case KvCacheQuant::F16:
            kv_bytes = f16_kv_bytes;
            break;
        case KvCacheQuant::Q8_0:
            kv_bytes = (f16_kv_bytes * 17ULL) / 32ULL;
            break;
        case KvCacheQuant::Q4_0:
            kv_bytes = (f16_kv_bytes * 9ULL) / 32ULL;
            break;
    }
    return meta.file_size_bytes + kv_bytes + kRuntimeOverhead;
}

} // namespace notedream