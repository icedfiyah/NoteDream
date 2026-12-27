//
// notedream::hardware_probe — implementation.
//
// Android: sysfs/procfs reads + dlopen probes for Vulkan / OpenCL / NNAPI / QNN.
// Host (Windows MSVC / Linux): clean snapshot via std::thread::hardware_concurrency().
//

#include "notedream/hardware_probe.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __ANDROID__
#include <dlfcn.h>
#include <dirent.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/system_properties.h>
#include <unistd.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace notedream {

// ===========================================================================
// CpuTopology
// ===========================================================================

uint32_t CpuTopology::big_core_mask() const {
    uint32_t mask = 0;
    for (int c : prime_cores) {
        if (c >= 0 && c < 32) mask |= (1u << static_cast<unsigned>(c));
    }
    for (int c : gold_cores) {
        if (c >= 0 && c < 32) mask |= (1u << static_cast<unsigned>(c));
    }
    return mask;
}

uint32_t CpuTopology::little_core_mask() const {
    uint32_t mask = 0;
    for (int c : silver_cores) {
        if (c >= 0 && c < 32) mask |= (1u << static_cast<unsigned>(c));
    }
    return mask;
}

// ===========================================================================
// Small file helpers
// ===========================================================================

namespace {

// Read whole small file; returns false if missing/unreadable.
bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool read_trimmed(const std::string& path, std::string& out) {
    if (!read_text_file(path, out)) return false;
    while (!out.empty() &&
           (out.back() == '\n' || out.back() == '\r' || out.back() == ' ' || out.back() == '\t')) {
        out.pop_back();
    }
    return true;
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// JSON string escaping (single line).
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string join_cores(const std::vector<int>& cores) {
    std::string out;
    for (size_t i = 0; i < cores.size(); ++i) {
        if (i) out += ',';
        out += std::to_string(cores[i]);
    }
    return out;
}

} // namespace

// ===========================================================================
// Android implementation
// ===========================================================================
#ifdef __ANDROID__

// ----- CPU topology via sysfs ----------------------------------------------

// Parse /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq (kHz).
static long long read_cpu_max_freq_khz(int cpu_id) {
    const std::string path =
        "/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) +
        "/cpufreq/cpuinfo_max_freq";
    std::string s;
    if (!read_trimmed(path, s)) return 0;
    try {
        return std::stoll(s);
    } catch (...) {
        return 0;
    }
}

// Read SoC name from /proc/device-tree compatible / /system build props.
static std::string read_soc_name() {
    auto read_prop = [](const char* key) -> std::string {
        char val[PROP_VALUE_MAX] = {};
        if (__system_property_get(key, val) > 0 && val[0] != '\0') {
            return std::string(val);
        }
        return {};
    };
    if (std::string soc = read_prop("ro.soc.model"); !soc.empty()) return soc;
    if (std::string chip = read_prop("ro.hardware.chipname"); !chip.empty()) return chip;

    std::string s;
    if (read_trimmed("/proc/device-tree/soc/compatible", s) ||
        read_trimmed("/sys/devices/soc0/machine", s) ||
        read_trimmed("/sys/devices/soc0/hw_platform", s)) {
        // Trim at first NUL / comma for readability.
        const size_t nul = s.find('\0');
        if (nul != std::string::npos) s.erase(nul);
        const size_t comma = s.find(',');
        if (comma != std::string::npos) s.erase(comma);
        if (!s.empty()) return s;
    }
    if (std::string plat = read_prop("ro.board.platform"); !plat.empty()) return plat;
    if (std::string hw = read_prop("ro.hardware"); !hw.empty()) return hw;

    std::string prop;
    if (read_trimmed("/proc/device-tree/model", prop)) {
        const size_t nul = prop.find('\0');
        if (nul != std::string::npos) prop.erase(nul);
        return prop;
    }
    return "unknown";
}

// RAM from /proc/meminfo (values in kB).
static void read_meminfo(uint64_t& total_bytes, uint64_t& available_bytes) {
    std::string line;
    std::ifstream in("/proc/meminfo");
    uint64_t mem_total_kb = 0, mem_available_kb = 0;
    while (std::getline(in, line)) {
        if (line.compare(0, 9, "MemTotal:") == 0) {
            mem_total_kb = std::strtoull(line.c_str() + 9, nullptr, 10);
        } else if (line.compare(0, 13, "MemAvailable:") == 0) {
            mem_available_kb = std::strtoull(line.c_str() + 13, nullptr, 10);
        }
        if (mem_total_kb && mem_available_kb) break;
    }
    total_bytes = mem_total_kb * 1024ull;
    available_bytes = mem_available_kb * 1024ull;
}

// Classify cores into prime/gold/silver by relative max frequency.
// SM8250-AB: 3.09 GHz prime, 2.42 GHz gold, 1.80 GHz silver.
static CpuTopology probe_cpu_topology() {
    CpuTopology topo;
    std::vector<long long> freqs(16, 0);
    int max_cpu = -1;
    for (int cpu = 0; cpu < 16; ++cpu) {
        const long long khz = read_cpu_max_freq_khz(cpu);
        if (khz == 0) {
            std::string probe;
            const bool exists = read_text_file(
                "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/online", probe);
            if (!exists && cpu >= 8) break;
            continue;
        }
        freqs[static_cast<size_t>(cpu)] = khz;
        max_cpu = cpu;
    }
    if (max_cpu < 0) return topo;
    topo.total_cores = max_cpu + 1;

    const long long max_f = *std::max_element(freqs.begin(), freqs.begin() + topo.total_cores);
    if (max_f <= 0) return topo;
    for (int cpu = 0; cpu <= max_cpu; ++cpu) {
        const long long f = freqs[static_cast<size_t>(cpu)];
        if (f <= 0) continue;
        const double rel = static_cast<double>(f) / static_cast<double>(max_f);
        if (rel >= 0.95) {
            topo.prime_cores.push_back(cpu);
        } else if (rel >= 0.70) {
            topo.gold_cores.push_back(cpu);
        } else {
            topo.silver_cores.push_back(cpu);
        }
    }
    return topo;
}

// ----- Vulkan probe via dlopen("libvulkan.so") ------------------------------

static void probe_vulkan(HardwareCapabilities& caps) {
    using PFN_vkGetInstanceProcAddr = void* (*)(void*, const char*);
    using PFN_vkCreateInstance = int (*)(const void*, const void*, const void*);
    using PFN_vkEnumeratePhysicalDevices = int (*)(void*, uint32_t*, void**);
    using PFN_vkGetPhysicalDeviceProperties = void (*)(void*, void*);

    static void* lib = []() -> void* {
        void* h = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        if (!h) h = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        return h;
    }();
    if (!lib) return;

    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
    if (!gipa) return;

    // Exact 64-bit Vulkan ABI layout (pNext is a pointer, NOT uint32_t).
    struct AppInfo {
        uint32_t type;
        const void* next;
        const char* name;
        uint32_t appVer;
        const char* engName;
        uint32_t engVer;
        uint32_t apiVersion;
    };
    struct InstCreateInfo {
        uint32_t type;
        const void* next;
        uint32_t flags;
        const AppInfo* app;
        uint32_t layerCount;
        const char* const* layers;
        uint32_t extCount;
        const char* const* exts;
    };
    struct DeviceProps {
        uint32_t apiVersion; uint32_t driverVersion; uint32_t vendorID; uint32_t deviceID;
        uint32_t type; char deviceName[256];
        uint32_t limits[128]; char extra[512];
    };

    AppInfo app{};
    app.type = 0; // VK_STRUCTURE_TYPE_APPLICATION_INFO
    app.apiVersion = 1 << 22; // VK_API_VERSION_1_1
    app.name = "NoteDream";
    InstCreateInfo ici{};
    ici.type = 1; // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    ici.app = &app;

    void* instance = nullptr;
    auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    if (!create_instance || create_instance(&ici, nullptr, &instance) != 0 || !instance) {
        return;
    }

    caps.vulkan_available = true;

    auto enum_devs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        gipa(instance, "vkEnumeratePhysicalDevices"));
    uint32_t count = 0;
    if (enum_devs && enum_devs(instance, &count, nullptr) == 0 && count > 0) {
        std::vector<void*> devices(count, nullptr);
        if (enum_devs(instance, &count, devices.data()) == 0 && devices[0] != nullptr) {
            auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                gipa(instance, "vkGetPhysicalDeviceProperties"));
            if (get_props) {
                DeviceProps props{};
                get_props(devices[0], &props);
                caps.vulkan_device_name.assign(props.deviceName);
                if (props.apiVersion >= (1u << 22)) {
                    caps.vulkan_fp16_storage = true;
                }
            }
        }
    }
    using PFN_vkDestroyInstance = void (*)(void*, const void*);
    auto destroy_inst = reinterpret_cast<PFN_vkDestroyInstance>(gipa(instance, "vkDestroyInstance"));
    if (destroy_inst) destroy_inst(instance, nullptr);
    // Intentionally do NOT dlclose() vendor GPU libraries on Android.
}

// ----- OpenCL probe via dlopen("libOpenCL.so") ------------------------------

static void probe_opencl(HardwareCapabilities& caps) {
    using PFN_clGetPlatformIDs = int (*)(uint32_t, void*, uint32_t*);

    static void* lib = []() -> void* {
        void* h = dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        if (!h) h = dlopen("/vendor/lib64/libOpenCL.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        return h;
    }();
    if (!lib) return;

    auto get_platforms = reinterpret_cast<PFN_clGetPlatformIDs>(dlsym(lib, "clGetPlatformIDs"));
    if (!get_platforms) return;

    void* platform = nullptr;
    uint32_t nplat = 0;
    if (get_platforms(1, &platform, &nplat) == 0 && nplat > 0) {
        caps.opencl_available = true;
    }
    // Intentionally do NOT dlclose() libOpenCL.so on Android.
}

// ----- NNAPI probe via dlopen("libneuralnetworks.so") -----------------------

static void probe_nnapi(HardwareCapabilities& caps) {
    // Official API 29+ NNAPI C signatures:
    //   int ANeuralNetworks_getDeviceCount(uint32_t*)
    //   int ANeuralNetworks_getDevice(uint32_t, ANeuralNetworksDevice**)
    //   int ANeuralNetworksDevice_getName(const ANeuralNetworksDevice*, const char**)
    using PFN_getDeviceCount = int (*)(uint32_t*);
    using PFN_getDevice = int (*)(uint32_t, void**);
    using PFN_deviceGetName = int (*)(const void*, const char**);

    // Keep libneuralnetworks.so pinned for process lifetime: dlclose() unmaps
    // Qualcomm HIDL client code while HwBinder threads stay alive -> SIGSEGV.
    static void* lib = dlopen("libneuralnetworks.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    if (!lib) return;

    auto get_count = reinterpret_cast<PFN_getDeviceCount>(dlsym(lib, "ANeuralNetworks_getDeviceCount"));
    auto get_dev = reinterpret_cast<PFN_getDevice>(dlsym(lib, "ANeuralNetworks_getDevice"));
    auto dev_name = reinterpret_cast<PFN_deviceGetName>(dlsym(lib, "ANeuralNetworksDevice_getName"));
    if (!get_count || !get_dev || !dev_name) return;

    uint32_t count = 0;
    if (get_count(&count) == 0 && count > 0) {
        for (uint32_t i = 0; i < count; ++i) {
            void* dev = nullptr;
            if (get_dev(i, &dev) != 0 || !dev) continue;
            const char* name = nullptr;
            if (dev_name(dev, &name) == 0 && name) {
                const std::string lower = to_lower(std::string(name));
                if (lower.find("qti-hta") != std::string::npos ||
                    lower.find("qti-dsp") != std::string::npos) {
                    caps.nnapi_hexagon_available = true;
                    caps.nnapi_device_name.assign(name);
                    break;
                }
            }
        }
    }
}

// ----- QNN v66 probe via dlopen("libQnnHtp.so") -----------------------------

static void probe_qnn(HardwareCapabilities& caps) {
    static void* lib = []() -> void* {
        void* h = dlopen("libQnnHtp.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        if (!h) h = dlopen("libQnnHtpV66.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        return h;
    }();
    if (!lib) return;
    // Presence of the HTP runtime is sufficient evidence of QNN v66 support.
    caps.qnn_v66_available = true;
}

#endif // __ANDROID__

// ===========================================================================
// Host implementation (Windows / Linux non-Android)
// ===========================================================================
#ifndef __ANDROID__

static CpuTopology probe_cpu_topology_host() {
    CpuTopology topo;
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
    topo.total_cores = static_cast<int>(hc);
    // Host heuristic: split the machine in half for demo purposes.
    const int split = static_cast<int>(hc) / 2;
    for (int i = 0; i < static_cast<int>(hc); ++i) {
        if (i < split) topo.silver_cores.push_back(i);
        else topo.gold_cores.push_back(i);
    }
    return topo;
}

static HardwareCapabilities probe_hardware_host() {
    HardwareCapabilities caps;
    caps.cpu = probe_cpu_topology_host();
    caps.soc_name = "host";
    caps.vulkan_available = false;
    caps.opencl_available = false;
    caps.nnapi_hexagon_available = false;
    caps.qnn_v66_available = false;
    caps.total_ram_bytes = 0;
    caps.available_ram_bytes = 0;
    return caps;
}

#endif // !__ANDROID__

// ===========================================================================
// Public API
// ===========================================================================

HardwareCapabilities probe_hardware() {
    HardwareCapabilities caps;
#ifdef __ANDROID__
    caps.cpu = probe_cpu_topology();
    caps.soc_name = read_soc_name();
    read_meminfo(caps.total_ram_bytes, caps.available_ram_bytes);
    probe_vulkan(caps);
    probe_opencl(caps);
    probe_nnapi(caps);
    probe_qnn(caps);
#else
    caps = probe_hardware_host();
#endif
    return caps;
}

bool pin_current_thread_big_cores(const CpuTopology& topo) {
    const uint32_t mask = topo.big_core_mask();
    if (mask == 0) return false;
#ifdef __ANDROID__
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : topo.prime_cores) CPU_SET(c, &set);
    for (int c : topo.gold_cores) CPU_SET(c, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#elif defined(_WIN32)
    (void)mask;
    return true; // Safe no-op on Windows host.
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : topo.prime_cores) CPU_SET(c, &set);
    for (int c : topo.gold_cores) CPU_SET(c, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#endif
}

bool pin_current_thread_little_cores(const CpuTopology& topo) {
    const uint32_t mask = topo.little_core_mask();
    if (mask == 0) return false;
#ifdef __ANDROID__
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : topo.silver_cores) CPU_SET(c, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#elif defined(_WIN32)
    (void)mask;
    return true; // Safe no-op on Windows host.
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : topo.silver_cores) CPU_SET(c, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#endif
}

std::string capabilities_to_json(const HardwareCapabilities& caps) {
    std::ostringstream j;
    j << '{';
    j << "\"soc\":\"" << json_escape(caps.soc_name) << "\",";
    j << "\"cpu\":{";
    j << "\"total_cores\":" << caps.cpu.total_cores << ',';
    j << "\"prime_cores\":[" << join_cores(caps.cpu.prime_cores) << "],";
    j << "\"gold_cores\":[" << join_cores(caps.cpu.gold_cores) << "],";
    j << "\"silver_cores\":[" << join_cores(caps.cpu.silver_cores) << "],";
    j << "\"big_core_mask\":" << caps.cpu.big_core_mask() << ',';
    j << "\"little_core_mask\":" << caps.cpu.little_core_mask();
    j << "},";
    j << "\"vulkan\":{\"available\":" << (caps.vulkan_available ? "true" : "false") << ',';
    j << "\"fp16_storage\":" << (caps.vulkan_fp16_storage ? "true" : "false") << ',';
    j << "\"device_name\":\"" << json_escape(caps.vulkan_device_name) << "\"},";
    j << "\"opencl\":{\"available\":" << (caps.opencl_available ? "true" : "false") << "},";
    j << "\"nnapi\":{\"hexagon\":" << (caps.nnapi_hexagon_available ? "true" : "false") << ',';
    j << "\"device_name\":\"" << json_escape(caps.nnapi_device_name) << "\"},";
    j << "\"qnn\":{\"v66\":" << (caps.qnn_v66_available ? "true" : "false") << "},";
    j << "\"ram\":{\"total_bytes\":" << caps.total_ram_bytes << ',';
    j << "\"available_bytes\":" << caps.available_ram_bytes;
    j << "}";
    j << '}';
    return j.str();
}

} // namespace notedream