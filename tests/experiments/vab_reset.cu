// SPDX-License-Identifier: MIT
// Linux/CUDA: distinguish CURRENT-induced clearing from idle-time clearing.
// Build from repository root:
// nvcc -O2 -std=c++14 -I kernel-open/nvidia-uvm -I kernel-open/common/inc \
//     tests/experiments/vab_reset.cu -o /tmp/vab_reset
// Requires uvm_enable_builtin_tests=1 at module load and uvm_perf_vab_mode=0.
// Run on an idle, non-MIG GPU: CUDA_VISIBLE_DEVICES=0 /tmp/vab_reset 1000 256
// With clean baselines and a successful retouch control:
//   A first=1, A second=0, B first=1: evidence of dump-induced clearing.
//   A first=1, B first=0: evidence of clearing without an intervening dump.
//   A first=1, A second=1, B first=1: retention over the observed window.
// Repeat with different waits. A bit that never responds to a touch is inconclusive.
#include <cuda_runtime.h>
#include "uvm_test_ioctl.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
using Bitmap = std::vector<NvU64>;
using namespace std::chrono;

static void check(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

static void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

// One GPU thread, one store, to an already resident page.
__global__ void touch(volatile unsigned *page, unsigned value)
{
    *page = value;
}

static Clock::time_point access(unsigned *page)
{
    static unsigned value = 0;
    touch<<<1, 1>>>(page, ++value);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    return Clock::now();
}

static void check_mode()
{
    std::ifstream mode("/sys/module/nvidia_uvm/parameters/uvm_perf_vab_mode");
    unsigned value;
    require(bool(mode >> value) && value == 0, "Set uvm_perf_vab_mode=0 before running");
}

// Find CUDA's existing UVM fd by querying residency of our managed address.
// Opening /dev/nvidia-uvm again would create a different VA space.
static int find_uvm_fd(const unsigned *page)
{
    DIR *dir = opendir("/proc/self/fd");
    require(dir != nullptr, "Cannot enumerate /proc/self/fd");
    int result = -1;
    while (auto *entry = readdir(dir)) {
        char *end;
        long fd = std::strtol(entry->d_name, &end, 10);
        if (*end || fd < 0)
            continue;
        char path[128], target[256] = {};
        std::snprintf(path, sizeof(path), "/proc/self/fd/%ld", fd);
        if (readlink(path, target, sizeof(target) - 1) < 0 ||
            std::strcmp(target, "/dev/nvidia-uvm") != 0)
            continue;
        UVM_TEST_VA_RESIDENCY_INFO_PARAMS p{};
        p.lookup_address = reinterpret_cast<NvU64>(page);
        if (ioctl(fd, UVM_TEST_VA_RESIDENCY_INFO, &p) == 0 && p.rmStatus == NV_OK && p.resident_on_count) {
            result = static_cast<int>(fd);
            break;
        }
    }
    closedir(dir);
    require(result >= 0, "Cannot query CUDA's UVM fd; load with uvm_enable_builtin_tests=1");
    return result;
}

static NvU64 physical_address(int fd, const NvProcessorUuid &uuid, const unsigned *page)
{
    UVM_TEST_VA_RESIDENCY_INFO_PARAMS p{};
    p.lookup_address = reinterpret_cast<NvU64>(page);
    require(ioctl(fd, UVM_TEST_VA_RESIDENCY_INFO, &p) == 0 && p.rmStatus == NV_OK,
            "Residency query failed");
    for (unsigned i = 0; i < p.resident_on_count; ++i)
        if (std::memcmp(&p.resident_on[i], &uuid, sizeof(uuid)) == 0)
            return p.resident_physical_address[i];
    throw std::runtime_error("Target page is not GPU resident");
}

static Bitmap current(int fd, UVM_TEST_DUMP_ACCESS_BITS_PARAMS &p)
{
    Bitmap bits(p.current_bits_length);
    p.current_bits = bits.data();
    require(ioctl(fd, UVM_TEST_DUMP_ACCESS_BITS, &p) == 0, "CURRENT ioctl failed");
    if (p.rmStatus != NV_OK) {
        std::fprintf(stderr, "CURRENT RM status: 0x%x\n", unsigned(p.rmStatus));
        throw std::runtime_error("CURRENT dump failed");
    }
    return bits;
}

static unsigned count(const Bitmap &bits)
{
    unsigned n = 0;
    for (NvU64 word : bits)
        n += __builtin_popcountll(word);
    return n;
}

static bool is_set(const Bitmap &bits, unsigned bit)
{
    return (bits[bit / 64] >> (bit % 64)) & 1;
}

static bool report(int fd, UVM_TEST_DUMP_ACCESS_BITS_PARAMS &p, unsigned bit,
                   const char *label, Clock::time_point start)
{
    // Record request time, since the dump itself may take appreciable time.
    double ms = duration<double, std::milli>(Clock::now() - start).count();
    Bitmap bits = current(fd, p);
    double end = duration<double, std::milli>(Clock::now() - start).count();
    bool set = is_set(bits, bit);
    std::printf("  %-25s bit=%d  total_set=%u  request=%8.3f ms  done=%8.3f ms\n",
                label, int(set), count(bits), ms, end);
    return set;
}

int main(int argc, char **argv)
{
    try {
        require(argc <= 4, "Usage: vab_reset [wait_ms=1000] [allocation_mib=256] [known_bit]");
        int wait_ms = argc > 1 ? std::stoi(argv[1]) : 1000;
        int mib = argc > 2 ? std::stoi(argv[2]) : 256;
        require(wait_ms > 0 && mib > 0, "Use positive wait and allocation sizes");
        check_mode();
        check(cudaSetDevice(0));
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        require(prop.managedMemory && prop.concurrentManagedAccess, "Requires concurrent managed access");
        size_t bytes = size_t(mib) * 1024 * 1024;
        size_t free_bytes, total_bytes;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        require(bytes < free_bytes / 2, "Choose an allocation comfortably below free VRAM");
        unsigned *allocation;
        check(cudaMallocManaged(&allocation, bytes));
        std::memset(allocation, 0, bytes);
#if CUDART_VERSION >= 13000
        cudaMemLocation location{};
        location.type = cudaMemLocationTypeDevice;
        location.id = 0;
        check(cudaMemPrefetchAsync(allocation, bytes, location, 0));
#else
        check(cudaMemPrefetchAsync(allocation, bytes, 0));
#endif
        check(cudaDeviceSynchronize());
        access(allocation); // Warm up the kernel on a different virtual page.
        unsigned *page = allocation + bytes / (2 * sizeof(unsigned));

        int fd = find_uvm_fd(page);
        UVM_TEST_DUMP_ACCESS_BITS_PARAMS p{};
        std::memcpy(&p.gpu_uuid, &prop.uuid, sizeof(p.gpu_uuid));
        p.mode = UVM_ACCESS_BITS_DUMP_MODE_CURRENT;
        // Length query only; the driver does not sample CURRENT here.
        require(ioctl(fd, UVM_TEST_DUMP_ACCESS_BITS, &p) == 0 && p.rmStatus == NV_OK && p.current_bits_length,
                "VAB bitmap unavailable on this GPU");
        NvU64 physical = physical_address(fd, p.gpu_uuid, page);
        std::printf("GPU=%s allocation=%d MiB target=%p physical=0x%llx granularity=%llu KiB wait=%d ms\n",
                    prop.name, mib, static_cast<void *>(page), (unsigned long long)physical,
                    (unsigned long long)p.granularity_size_kb, wait_ms);

        // Find an empirically associated bit, without assuming a physical-to-bit mapping.
        current(fd, p); // Discard any initial migration/initialization activity.
        std::this_thread::sleep_for(milliseconds(wait_ms));
        Bitmap before = current(fd, p);
        access(page);
        Bitmap after = current(fd, p);
        require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during calibration");
        std::vector<unsigned> rising;
        for (unsigned bit = 0; bit < after.size() * 64; ++bit)
            if (!is_set(before, bit) && is_set(after, bit))
                rising.push_back(bit);
        std::printf("Calibration: set before=%u after=%u; rising bits:", count(before), count(after));
        for (unsigned bit : rising)
            std::printf(" %u", bit);
        std::puts("");
        if (argc < 4 && rising.size() != 1) {
            std::puts("INCONCLUSIVE: no unique rising bit; repeat or supply an independently mapped bit index.");
            check(cudaFree(allocation));
            return 2;
        }
        unsigned long index = argc >= 4 ? std::stoul(argv[3]) : rising[0];
        require(index < after.size() * 64, "Bit index out of range");
        unsigned bit = static_cast<unsigned>(index);
        std::printf("Tracking bit %u (%s)\n", bit, argc >= 4 ? "user-supplied" : "empirical candidate");

        for (int trial = 1; trial <= 3; ++trial) {
            std::printf("\nTrial %d\n", trial);
            std::puts("A: touch, CURRENT, CURRENT, wait, CURRENT");
            report(fd, p, bit, "baseline", Clock::now());
            auto start = access(page);
            report(fd, p, bit, "first", start);
            report(fd, p, bit, "second (immediate)", start);
            std::this_thread::sleep_until(start + milliseconds(wait_ms));
            report(fd, p, bit, "third (after wait)", start);

            std::puts("B: touch, wait WITHOUT dumps, CURRENT");
            report(fd, p, bit, "baseline", Clock::now());
            start = access(page);
            std::this_thread::sleep_until(start + milliseconds(wait_ms));
            report(fd, p, bit, "first (after wait)", start);

            std::puts("C: retouch, CURRENT (positive control)");
            report(fd, p, bit, "baseline", Clock::now());
            start = access(page);
            report(fd, p, bit, "first", start);

            std::puts("D: no touch, wait, CURRENT (negative control)");
            start = Clock::now();
            report(fd, p, bit, "baseline", start);
            std::this_thread::sleep_until(start + milliseconds(wait_ms));
            report(fd, p, bit, "after wait", start);
            require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed");
            check_mode();
        }
        check(cudaFree(allocation));
    }
    catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
