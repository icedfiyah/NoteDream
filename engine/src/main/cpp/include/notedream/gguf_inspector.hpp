#ifndef NOTEDREAM_GGUF_INSPECTOR_HPP
#define NOTEDREAM_GGUF_INSPECTOR_HPP

#include <cstdint>
#include <optional>
#include <string>

#include "notedream/types.hpp"

namespace notedream {

// Inspect a GGUF file on disk. Returns std::nullopt on failure;
// if error_out is non-null it receives a human-readable diagnostic.
std::optional<ModelMetadata> inspect_gguf_file(const std::string& path,
                                               std::string* error_out = nullptr);

// Inspect an in-memory GGUF buffer (magic "GGUF", version 2 or 3).
std::optional<ModelMetadata> inspect_gguf_bytes(const uint8_t* data,
                                                size_t size,
                                                std::string* error_out = nullptr);

// Estimates total RAM (weights + KV cache + 256 MiB runtime overhead) for a
// model at the given context_size (0 = 4096 default baseline) and KV quant.
std::uint64_t estimate_model_ram_bytes(const ModelMetadata& meta,
                                       std::uint32_t context_size = 4096,
                                       KvCacheQuant kv_quant = KvCacheQuant::F16);

} // namespace notedream

#endif // NOTEDREAM_GGUF_INSPECTOR_HPP