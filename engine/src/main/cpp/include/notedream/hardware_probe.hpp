#pragma once
//
// notedream::hardware_probe
//
// Runtime hardware discovery for the NoteDream engine.
// Targets Samsung Note 20 Ultra (Snapdragon 865+, SM8250-AB) on Android,
// but degrades to a clean host snapshot (Windows MSVC / Linux) so that
// host builds compile and run without errors.
//
// C++20. Compiles under Android NDK Clang 17+ (arm64-v8a) and Windows MSVC.
//

#include <cstdint>
#include <string>
#include <vector>

namespace notedream {

// ---------------------------------------------------------------------------
// CPU topology: big.LITTLE classification of logical cores.
// SM8250-AB reference: CPU0-3 Silver (A55 @ 1.80 GHz),
// CPU4-6 Gold (A77 @ 2.42 GHz), CPU7 Prime (A77 @ 3.09 GHz).
// ---------------------------------------------------------------------------
struct CpuTopology {
    std::vector<int> prime_cores;
    std::vector<int> gold_cores;
    std::vector<int> silver_cores;
    int total_cores = 0;

    // Bitmask of all performance cores (prime + gold).
    uint32_t big_core_mask() const;
    // Bitmask of all efficiency cores (silver).
    uint32_t little_core_mask() const;
};

// ---------------------------------------------------------------------------
// Full device capability snapshot.
// ---------------------------------------------------------------------------
struct HardwareCapabilities {
    CpuTopology cpu;

    std::string soc_name;

    bool vulkan_available = false;
    bool vulkan_fp16_storage = false;
    std::string vulkan_device_name;

    bool opencl_available = false;

    bool nnapi_hexagon_available = false;
    std::string nnapi_device_name;

    bool qnn_v66_available = false;

    uint64_t total_ram_bytes = 0;
    uint64_t available_ram_bytes = 0;
};

// Probe the current device. On Android reads sysfs/procfs and dlopen()s the
// accelerator runtimes; on non-Android hosts returns a clean host snapshot
// built from std::thread::hardware_concurrency().
HardwareCapabilities probe_hardware();

// Pin the calling thread to the given core sets.
// Android/Linux: sched_setaffinity. Windows host: safe no-op returning true.
bool pin_current_thread_big_cores(const CpuTopology& topo);
bool pin_current_thread_little_cores(const CpuTopology& topo);

// Serialize a capability snapshot to a single-line JSON object.
std::string capabilities_to_json(const HardwareCapabilities& caps);

} // namespace notedream