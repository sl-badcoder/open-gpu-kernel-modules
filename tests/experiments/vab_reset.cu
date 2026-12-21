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

#include <algorithm>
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

// Keep GPU execution active without issuing data loads or stores. The GPU's
// nanosecond timer avoids estimating elapsed time from a variable SM clock.
__global__ void spin_gpu(unsigned long long duration_ns)
{
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < duration_ns);
}

static void busy_wait(int sm_count, int wait_ms)
{
    spin_gpu<<<sm_count, 32>>>(1000000ULL * wait_ms);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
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

static void report(int fd, UVM_TEST_DUMP_ACCESS_BITS_PARAMS &p, const std::vector<unsigned> &candidates,
                   const char *label, Clock::time_point start)
{
    // Record request time, since the dump itself may take appreciable time.
    double ms = duration<double, std::milli>(Clock::now() - start).count();
    Bitmap bits = current(fd, p);
    double end = duration<double, std::milli>(Clock::now() - start).count();
    std::printf("  %-25s", label);
    for (unsigned bit : candidates)
        std::printf(" bit[%u]=%d", bit, int(is_set(bits, bit)));
    std::printf("  total_set=%u  request=%8.3f ms  done=%8.3f ms\n", count(bits), ms, end);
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
        NvU64 control_physical = physical_address(fd, p.gpu_uuid, allocation);
        std::printf("GPU=%s allocation=%d MiB target=%p physical=0x%llx granularity=%llu KiB wait=%d ms\n",
                    prop.name, mib, static_cast<void *>(page), (unsigned long long)physical,
                    (unsigned long long)p.granularity_size_kb, wait_ms);
        require(p.granularity_size_kb != 0, "Invalid VAB granularity");
        NvU64 granularity_bytes = p.granularity_size_kb * 1024;
        NvU64 linear_candidate = physical / granularity_bytes;
        std::printf("Zero-based linear mapping hypothesis: target bit=%llu control bit=%llu\n",
                    (unsigned long long)linear_candidate,
                    (unsigned long long)(control_physical / granularity_bytes));

        // Track all rising bits; a launch or unrelated traffic may affect multiple regions.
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
        std::vector<unsigned> candidates = rising;
        if (argc >= 4) {
            unsigned long index = std::stoul(argv[3]);
            require(index < after.size() * 64, "Bit index out of range");
            candidates = {static_cast<unsigned>(index)};
        }
        else if (linear_candidate < after.size() * 64 &&
                 std::find(candidates.begin(), candidates.end(), linear_candidate) == candidates.end()) {
            candidates.push_back(static_cast<unsigned>(linear_candidate));
        }
        if (candidates.empty()) {
            std::puts("INCONCLUSIVE: no rising bit and linear candidate outside bitmap; supply a verified bit index.");
            check(cudaFree(allocation));
            return 2;
        }
        std::sort(candidates.begin(), candidates.end());
        std::printf("Tracking candidate bits:");
        for (unsigned bit : candidates)
            std::printf(" %u", bit);
        std::puts("");

        for (int trial = 1; trial <= 3; ++trial) {
            std::printf("\nTrial %d\n", trial);
            std::puts("A: touch, CURRENT, CURRENT, wait, CURRENT");
            report(fd, p, candidates, "baseline", Clock::now());
            auto start = access(page);
            report(fd, p, candidates, "first", start);
            report(fd, p, candidates, "second (immediate)", start);
            std::this_thread::sleep_until(start + milliseconds(wait_ms));
            report(fd, p, candidates, "third (after wait)", start);

            std::puts("B: touch, wait WITHOUT dumps, CURRENT");
            report(fd, p, candidates, "baseline", Clock::now());
            start = access(page);
            std::this_thread::sleep_until(start + milliseconds(wait_ms));
            report(fd, p, candidates, "first (after wait)", start);

            std::puts("C: retouch, CURRENT (positive control)");
            report(fd, p, candidates, "baseline", Clock::now());
            start = access(page);
            report(fd, p, candidates, "first", start);

            std::puts("D: no touch, wait, CURRENT (negative control)");
            start = Clock::now();
            report(fd, p, candidates, "baseline", start);
            std::this_thread::sleep_until(start + milliseconds(wait_ms));
            report(fd, p, candidates, "after wait", start);

            if (control_physical / granularity_bytes != linear_candidate) {
                std::puts("E: touch different page, CURRENT (kernel launch control)");
                report(fd, p, candidates, "baseline", Clock::now());
                start = access(allocation);
                report(fd, p, candidates, "first", start);
            }
            require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed");
            require(physical_address(fd, p.gpu_uuid, allocation) == control_physical, "Control physical address changed");
            check_mode();
        }

        std::puts("\nF: repeat touch, CURRENT, CURRENT, wait, CURRENT ten times");
        report(fd, p, candidates, "initial baseline", Clock::now());
        for (int repetition = 1; repetition <= 10; ++repetition) {
            std::printf("Repetition %d/10\n", repetition);
            auto start = access(page);
            report(fd, p, candidates, "first", start);
            report(fd, p, candidates, "second (immediate)", start);
            std::this_thread::sleep_until(start + milliseconds(wait_ms));
            report(fd, p, candidates, "third (after wait)", start);
        }
        require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during F");
        check_mode();

        // Warm up the new kernel before taking the first baseline.
        busy_wait(prop.multiProcessorCount, 1);
        std::puts("\nG: GPU-active wait WITHOUT dumps (three repetitions)");
        for (int repetition = 1; repetition <= 3; ++repetition) {
            std::printf("Repetition %d/3\n", repetition);
            std::puts("  Control: no target touch, GPU busy, CURRENT");
            report(fd, p, candidates, "baseline", Clock::now());
            auto start = Clock::now();
            busy_wait(prop.multiProcessorCount, wait_ms);
            report(fd, p, candidates, "after GPU busy", start);

            std::puts("  Experiment: target touch, GPU busy, CURRENT");
            report(fd, p, candidates, "baseline", Clock::now());
            start = access(page);
            busy_wait(prop.multiProcessorCount, wait_ms);
            report(fd, p, candidates, "after GPU busy", start);
        }
        require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during G");
        check_mode();

        std::puts("\nH: repeat touch, CURRENT ten times without waiting");
        report(fd, p, candidates, "initial baseline", Clock::now());
        for (int repetition = 1; repetition <= 10; ++repetition) {
            std::printf("Repetition %d/10\n", repetition);
            auto start = access(page);
            report(fd, p, candidates, "after touch", start);
        }
        report(fd, p, candidates, "no further touch", Clock::now());
        require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during H");
        check_mode();
        check(cudaFree(allocation));
    }
    catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
