// SPDX-License-Identifier: MIT
// Linux/CUDA: distinguish CURRENT-induced clearing from idle-time clearing.
// Build from repository root:
// nvcc -arch=native -O2 -std=c++14 -I kernel-open/nvidia-uvm -I kernel-open/common/inc \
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

// Explicit L2-cached store. The .cg cache operator bypasses L1, and this
// kernel performs no target reads.
__global__ void store_l2(unsigned *page, unsigned value)
{
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(page), "r"(value) : "memory");
}

static Clock::time_point write_l2(unsigned *page)
{
    static unsigned value = 0x10000;
    store_l2<<<1, 1>>>(page, ++value);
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

// Read one of two nonzero words on the same cache line. Make the address depend
// on the start clock and the end clock depend on the loaded value, so the load
// cannot move outside the timed interval. .ca permits L1; .cg bypasses it.
template<bool L1 = false>
__device__ static unsigned long long measure_read(const unsigned *page)
{
    unsigned long long start, address, elapsed;
    unsigned value;
    asm volatile("{\n\t.reg .u64 offset;\n\t"
                 "mov.u64 %0, %%clock64;\n\t"
                 "and.b64 offset, %0, 4;\n\t"
                 "add.u64 %1, %2, offset;\n\t"
                 "}" : "=l"(start), "=l"(address) : "l"(page));
    if (L1)
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    else
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    asm volatile("{\n\t.reg .u64 stop;\n\t"
                 ".reg .pred valid;\n\t"
                 "setp.ne.u32 valid, %2, 0;\n\t"
                 "mov.u64 stop, %1;\n\t"
                 "@valid mov.u64 stop, %%clock64;\n\t"
                 "sub.u64 %0, stop, %1;\n\t"
                 "}" : "=l"(elapsed) : "l"(start), "r"(value));
    return elapsed;
}

__global__ void timed_read(const unsigned *page, unsigned long long *cycles, bool pair)
{
    unsigned long long first = measure_read(page);
    if (pair)
        cycles[1] = measure_read(page);
    cycles[0] = first; // Store the timing in the separate control page.
}

static Clock::time_point read_page(const unsigned *page, unsigned long long *cycles, bool pair = false)
{
    timed_read<<<1, 1>>>(page, cycles, pair);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    return Clock::now();
}

// Mapped, pinned system memory. The CPU writes request and the GPU writes
// completed; each has exactly one writer. No target VRAM writes are needed.
struct L1Mailbox {
    alignas(64) unsigned request;
    alignas(64) unsigned completed;
    unsigned long long cycles[34];
    unsigned smids[34];
    unsigned long long store_issue_cycles[10];
    unsigned long long fence_cycles[2];
};

enum class PersistentAccess { L1Read, WriteBack, L2Store, Alternating, Refill };

__device__ static void complete_step(L1Mailbox *mailbox, unsigned step)
{
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&mailbox->completed), "r"(step) : "memory");
}

template<bool L1 = true>
__device__ static void record_read(const unsigned *page, L1Mailbox *mailbox, unsigned index)
{
    unsigned sm;
    mailbox->cycles[index] = measure_read<L1>(page);
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    mailbox->smids[index] = sm;
}

// Store timing must account for store buffering. Record the clock after the
// store instruction and after a GPU-scope fence, without reading the target.
// The latter interval includes the fence overhead, not just the store itself.
template<bool L2Only>
__device__ static void record_store(unsigned *page, unsigned value, L1Mailbox *mailbox, unsigned index)
{
    unsigned long long start, address, issued, fenced;
    asm volatile("{\n\t.reg .u64 offset;\n\t"
                 "mov.u64 %0, %%clock64;\n\t"
                 "and.b64 offset, %0, 4;\n\t"
                 "add.u64 %1, %2, offset;\n\t"
                 "}" : "=l"(start), "=l"(address) : "l"(page));
    if (L2Only)
        asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");
    else
        asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");
    asm volatile("mov.u64 %0, %%clock64;\n\t"
                 "membar.gl;\n\t"
                 "mov.u64 %1, %%clock64;" : "=l"(issued), "=l"(fenced) :: "memory");
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    mailbox->store_issue_cycles[index - 1] = issued - start;
    mailbox->cycles[index] = fenced - start;
    mailbox->smids[index] = sm;
}

__device__ static unsigned long long measure_fence()
{
    unsigned long long start, end;
    asm volatile("mov.u64 %0, %%clock64;\n\t"
                 "membar.gl;\n\t"
                 "mov.u64 %1, %%clock64;" : "=l"(start), "=l"(end) :: "memory");
    return end - start;
}

// One thread remains on the same SM across CURRENT calls. Two no-access steps
// control for mailbox/launch traffic. The final reference compares L1 and L2
// with no intervening dump in this same kernel.
template<PersistentAccess Mode>
__global__ void l1_worker(unsigned *page, L1Mailbox *mailbox)
{
    constexpr unsigned windows = Mode == PersistentAccess::Refill ? 30 :
                                 Mode == PersistentAccess::Alternating ? 20 : 10;
    constexpr unsigned last_read = 3 + windows;
    constexpr bool stores = Mode == PersistentAccess::WriteBack || Mode == PersistentAccess::L2Store;
    complete_step(mailbox, 1); // Ready; no target read.
    for (unsigned step = 2; step <= last_read + 3; ++step) {
        unsigned long long start, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        unsigned request;
        do {
            // The request carries no memory payload. Avoid an acquire fence
            // and keep the polling loads from allocating L1 cache lines.
            asm volatile("ld.relaxed.sys.global.L1::no_allocate.u32 %0, [%1];"
                         : "=r"(request) : "l"(&mailbox->request) : "memory");
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            // Bound the wait even if a CURRENT ioctl stalls until kernel exit.
            if (request == 0xffffffffU || now - start > 2000000000ULL) {
                complete_step(mailbox, 0xffffffffU);
                return;
            }
        } while (request != step);

        if (stores && (step == 2 || step == last_read + 1)) {
            mailbox->fence_cycles[step == 2 ? 0 : 1] = measure_fence();
        }
        else if (step >= 3 && step <= last_read) {
            if (stores && step > 3) {
                // The initial .ca read warms the line before the store-only
                // windows. .wb uses coherent write-back caching; PTX does
                // not expose a store restricted to the private L1 cache.
                record_store<Mode == PersistentAccess::L2Store>(page, 0x20000 + step, mailbox, step - 3);
            }
            else if (step > 3 && ((Mode == PersistentAccess::Alternating && step % 2 == 1) ||
                                  (Mode == PersistentAccess::Refill && (step - 4) % 3 == 0))) {
                record_read<false>(page, mailbox, step - 3);
            }
            else {
                record_read(page, mailbox, step - 3);
            }
        }
        else if (step == last_read + 2) {
            record_read(page, mailbox, windows + 1);
            record_read(page, mailbox, windows + 2);
            record_read<false>(page, mailbox, windows + 3);
        }
        complete_step(mailbox, step);
    }
}

// Sweep the rest of the managed allocation through L2 to obtain a cold-read
// reference. Reserve the first MiB for output and skip the target cache line.
__global__ void sweep_cache(unsigned *allocation, size_t words, const unsigned *target)
{
    size_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = 0;
    for (size_t i = 1024 * 1024 / sizeof(unsigned) + thread * 8;
         i < words; i += size_t(gridDim.x) * blockDim.x * 8) {
        const unsigned *address = allocation + i;
        if (address < target || address >= target + 32) {
            unsigned value;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
            sum += value;
        }
    }
    allocation[thread] = sum;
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

static void wait_for_step(L1Mailbox *mailbox, unsigned step)
{
    auto deadline = Clock::now() + seconds(3);
    while (true) {
        unsigned completed = __atomic_load_n(&mailbox->completed, __ATOMIC_ACQUIRE);
        if (completed == step)
            return;
        require(completed != 0xffffffffU && Clock::now() < deadline,
                "L1 test handshake timed out; CURRENT may require an idle GPU");
        std::this_thread::yield();
    }
}

template<PersistentAccess Mode = PersistentAccess::L1Read>
static void run_l1_test(int fd, UVM_TEST_DUMP_ACCESS_BITS_PARAMS &p,
                        const std::vector<unsigned> &candidates, unsigned *page)
{
    constexpr bool stores = Mode == PersistentAccess::WriteBack || Mode == PersistentAccess::L2Store;
    constexpr bool alternating = Mode == PersistentAccess::Alternating;
    constexpr bool refill = Mode == PersistentAccess::Refill;
    constexpr unsigned windows = refill ? 30 : alternating ? 20 : 10;
    constexpr unsigned last_read = 3 + windows;
    // Both words must be nonzero for the timer's data-dependent end clock.
    access(page + 1);
    L1Mailbox *host, *device;
    check(cudaHostAlloc(reinterpret_cast<void **>(&host), sizeof(*host), cudaHostAllocMapped));
    std::memset(host, 0, sizeof(*host));
    try {
        check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device), host, 0));
        l1_worker<Mode><<<1, 1>>>(page, device);
        check(cudaGetLastError());
        wait_for_step(host, 1);
        report(fd, p, candidates, "initial baseline", Clock::now());

        for (unsigned step = 2; step <= last_read + 3; ++step) {
            // The thread waits without target accesses until the next request.
            __atomic_store_n(&host->request, step, __ATOMIC_RELEASE);
            wait_for_step(host, step);
            if (step == last_read + 3)
                break;
            const char *label = step == 2 ? (stores ? "fence-only control" : "mailbox-only control") :
                                step == 3 ? "warm-up L1 read" :
                                step == last_read + 1 ? (stores ? "no further store" : "no further read") :
                                step == last_read + 2 ? "same-kernel reference" :
                                Mode == PersistentAccess::L2Store ? "after L2-only store" :
                                stores ? "after write-back store" :
                                alternating && step % 2 == 1 ? "after L2-only read" : "after L1 read";
            if (refill && step >= 4 && step <= last_read) {
                const char *labels[] = {"after L2-only read", "after L1-enabled read", "after L1 reread"};
                label = labels[(step - 4) % 3];
            }
            if (step >= 4 && step <= last_read)
                std::printf("Repetition %u/%u\n", step - 3, windows);
            report(fd, p, candidates, label, Clock::now());
            require(__atomic_load_n(&host->completed, __ATOMIC_ACQUIRE) == step,
                    "L1 worker stopped during CURRENT; the result is inconclusive");
        }
        check(cudaDeviceSynchronize());
        std::puts(stores ? "Read and store timing in SM cycles (0 means invalid timing):" :
                           "Read latency in SM cycles (0 means invalid timing):");
        std::printf("  Warm-up: %llu (SM %u)\n", host->cycles[0], host->smids[0]);
        if (stores)
            std::printf("  Fence-only controls (before, after): %llu, %llu\n",
                        host->fence_cycles[0], host->fence_cycles[1]);
        for (unsigned i = 1; i <= windows; ++i) {
            if (stores)
                std::printf("  Store %u/10: issue=%llu cycles, store+GPU fence=%llu cycles (SM %u)\n",
                            i, host->store_issue_cycles[i - 1], host->cycles[i], host->smids[i]);
            else if (alternating)
                std::printf("  Pair %u/10 %s: %llu (SM %u)\n", (i + 1) / 2,
                            i % 2 ? "L1-enabled" : "L2-only", host->cycles[i], host->smids[i]);
            else if (refill) {
                const char *labels[] = {"L2-only", "L1-enabled", "L1 reread"};
                std::printf("  Triplet %u/10 %s: %llu (SM %u)\n", (i + 2) / 3,
                            labels[(i - 1) % 3], host->cycles[i], host->smids[i]);
            }
            else
                std::printf("  Repetition %u/10: %llu (SM %u)\n", i, host->cycles[i], host->smids[i]);
        }
        std::printf("  Same-kernel L1-enabled reference: %llu, %llu\n", host->cycles[windows + 1], host->cycles[windows + 2]);
        std::printf("  Same-kernel L2-only reference: %llu\n", host->cycles[windows + 3]);
        for (unsigned i = 1; i <= windows + 3; ++i) {
            if (host->smids[i] != host->smids[0]) {
                std::puts("INCONCLUSIVE: GPU thread changed SM during the L1 test");
                break;
            }
        }
    }
    catch (...) {
        __atomic_store_n(&host->request, 0xffffffffU, __ATOMIC_RELEASE);
        cudaDeviceSynchronize();
        cudaFreeHost(host);
        throw;
    }
    check(cudaFreeHost(host));
}

int main(int argc, char **argv)
{
    try {
        require(argc <= 4, "Usage: vab_reset [wait_ms=1000] [allocation_mib=256] [known_bit]");
        int wait_ms = argc > 1 ? std::stoi(argv[1]) : 1000;
        int mib = argc > 2 ? std::stoi(argv[2]) : 256;
        require(wait_ms > 0 && mib > 0, "Use positive wait and allocation sizes");
        check_mode();
        check(cudaSetDeviceFlags(cudaDeviceMapHost));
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

        // Run the write experiment before I reads the control page on the CPU.
        std::puts("\nK: L2-cached stores, ten consecutive CURRENT windows");
        if (control_physical / granularity_bytes != linear_candidate) {
            write_l2(allocation); // Warm up the store kernel on the control page.
            report(fd, p, candidates, "control baseline", Clock::now());
            auto start = write_l2(allocation);
            report(fd, p, candidates, "write different page", start);
        }
        report(fd, p, candidates, "initial baseline", Clock::now());
        auto start = write_l2(page);
        report(fd, p, candidates, "warm-up L2 store", start);
        for (int repetition = 1; repetition <= 10; ++repetition) {
            std::printf("Repetition %d/10\n", repetition);
            start = write_l2(page);
            report(fd, p, candidates, "after L2 store", start);
        }
        report(fd, p, candidates, "no further store", Clock::now());
        require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during K");
        require(physical_address(fd, p.gpu_uuid, allocation) == control_physical, "Control physical address changed during K");
        check_mode();

        std::puts("\nI: read-only target accesses through L2, ten consecutive CURRENT windows");
        std::printf("Reported L2 size: %d KiB\n", prop.l2CacheSize / 1024);
        if (control_physical / granularity_bytes == linear_candidate) {
            std::puts("INCONCLUSIVE: timing output may share the target VAB region");
        }
        else {
            // Both words read by the clock-dependent address must be nonzero.
            // Initialize the second words before the read-only measurement.
            access(page + 1);
            access(allocation + 1);
            // Timing writes go to the existing control page, which E established
            // did not set the target bit. Read timings on the CPU only at the end.
            auto *cycles = reinterpret_cast<unsigned long long *>(allocation + 32);
            read_page(allocation, cycles + 11); // Warm up the read kernel.
            report(fd, p, candidates, "control baseline", Clock::now());
            auto start = read_page(allocation, cycles + 11);
            report(fd, p, candidates, "read different page", start);

            const bool sweep = prop.l2CacheSize > 0 && bytes > 1024 * 1024 + 2 * size_t(prop.l2CacheSize);
            if (sweep) {
                sweep_cache<<<256, 128>>>(allocation, bytes / sizeof(unsigned), page);
                check(cudaGetLastError());
                check(cudaDeviceSynchronize());
            }
            else {
                std::puts("Allocation too small for a cold-cache reference; measuring repeated reads only");
            }
            report(fd, p, candidates, "initial baseline", Clock::now());
            start = read_page(page, cycles);
            report(fd, p, candidates, sweep ? "read after cache sweep" : "warm-up read", start);
            for (int repetition = 1; repetition <= 10; ++repetition) {
                std::printf("Repetition %d/10\n", repetition);
                start = read_page(page, cycles + repetition);
                report(fd, p, candidates, "after read", start);
            }
            report(fd, p, candidates, "no further read", Clock::now());
            start = read_page(page, cycles + 12, true);
            report(fd, p, candidates, "two reads in one kernel", start);
            require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during I");
            require(physical_address(fd, p.gpu_uuid, allocation) == control_physical, "Control physical address changed during I");
            check_mode();

            unsigned long long timings[14];
            std::memcpy(timings, cycles, sizeof(timings));
            std::printf("Read latency in SM cycles (0 means invalid timing):\n");
            std::printf("  %s: %llu\n", sweep ? "After cache sweep" : "Warm-up", timings[0]);
            for (int repetition = 1; repetition <= 10; ++repetition)
                std::printf("  Repetition %d/10: %llu\n", repetition, timings[repetition]);
            std::printf("  Back-to-back reference: %llu, %llu\n", timings[12], timings[13]);
        }

        std::puts("\nJ: L1-enabled reads in a single persistent kernel, ten consecutive CURRENT windows");
        if (prop.canMapHostMemory && prop.major >= 7) {
            run_l1_test(fd, p, candidates, page);
            require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during J");
            check_mode();

            std::puts("\nL: write-back stores to an L1-warmed line in a single persistent kernel");
            run_l1_test<PersistentAccess::WriteBack>(fd, p, candidates, page);
            require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during L");
            check_mode();

            std::puts("\nM: alternate L1-enabled and L2-only reads, each followed by CURRENT (ten pairs)");
            run_l1_test<PersistentAccess::Alternating>(fd, p, candidates, page);
            require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during M");
            check_mode();

            std::puts("\nN: L2-only read, L1-enabled read, L1-enabled reread (ten triplets, CURRENT after each)");
            run_l1_test<PersistentAccess::Refill>(fd, p, candidates, page);
            require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during N");
            check_mode();

            std::puts("\nO: timed L2-only stores in a single persistent kernel (comparison for L)");
            run_l1_test<PersistentAccess::L2Store>(fd, p, candidates, page);
            require(physical_address(fd, p.gpu_uuid, page) == physical, "Target physical address changed during O");
            check_mode();
        }
        else {
            std::puts("INCONCLUSIVE: L1 test requires mapped host memory and system-scope GPU synchronization");
        }
        check(cudaFree(allocation));
    }
    catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
