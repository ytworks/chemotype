/*
 * Native CPU kernel for scaf: AND + popcount over packed uint64[32] fingerprints.
 *
 * Plain C, loaded with ctypes (no Python API). It implements exactly the
 * contract of kernel_cpu.similarity_hits and must return the same pairs as the
 * NumPy fallback; the test suite compares the two.
 *
 * The scoring loop is compiled several times (AVX-512 VPOPCNTDQ, AVX2, POPCNT,
 * generic) and the best variant for the running CPU is picked on first use, so
 * one binary is portable across x86-64 machines.
 */
#include <stddef.h>
#include <stdint.h>

#define FP_WORDS 32

/* Number of common ON bits of one reference with each of n targets. */
#define COMMON_BITS_BODY                                                       \
    for (int64_t i = 0; i < n; ++i) {                                         \
        const uint64_t *t = targets + i * FP_WORDS;                           \
        uint64_t c = 0;                                                       \
        for (int k = 0; k < FP_WORDS; ++k)                                    \
            c += (uint64_t)__builtin_popcountll(t[k] & ref[k]);               \
        out[i] = (int32_t)c;                                                  \
    }

static void common_bits_generic(const uint64_t *targets, int64_t n, const uint64_t *ref, int32_t *out)
{
    COMMON_BITS_BODY
}

typedef void (*common_bits_fn)(const uint64_t *, int64_t, const uint64_t *, int32_t *);

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("popcnt")))
static void common_bits_popcnt(const uint64_t *targets, int64_t n, const uint64_t *ref, int32_t *out)
{
    COMMON_BITS_BODY
}

__attribute__((target("avx2,popcnt")))
static void common_bits_avx2(const uint64_t *targets, int64_t n, const uint64_t *ref, int32_t *out)
{
    COMMON_BITS_BODY
}

__attribute__((target("avx512f,avx512vl,avx512vpopcntdq")))
static void common_bits_avx512(const uint64_t *targets, int64_t n, const uint64_t *ref, int32_t *out)
{
    COMMON_BITS_BODY
}

static const char *variant_name = "generic";

static common_bits_fn pick_common_bits(void)
{
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512vpopcntdq") && __builtin_cpu_supports("avx512vl")) {
        variant_name = "avx512vpopcntdq";
        return common_bits_avx512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) {
        variant_name = "avx2";
        return common_bits_avx2;
    }
    if (__builtin_cpu_supports("popcnt")) {
        variant_name = "popcnt";
        return common_bits_popcnt;
    }
    return common_bits_generic;
}
#else
static const char *variant_name = "generic";
static common_bits_fn pick_common_bits(void) { return common_bits_generic; }
#endif

static common_bits_fn common_bits_impl = 0;

static inline void common_bits(const uint64_t *targets, int64_t n, const uint64_t *ref, int32_t *out)
{
    if (!common_bits_impl) common_bits_impl = pick_common_bits();   /* idempotent, so benign if raced */
    common_bits_impl(targets, n, ref, out);
}

static int64_t lower_bound(const int64_t *b, int64_t n, int64_t value)
{
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (b[mid] < value) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static int64_t upper_bound(const int64_t *b, int64_t n, int64_t value)
{
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (b[mid] <= value) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/* Targets per cache block: 1024 fingerprints are 256 KiB, which stays in L2 while
   every reference is scored against them. */
#define BLOCK_TARGETS 1024

/*
 * All (reference, target) pairs with (p + q) * c >= p * (a + b), i.e. Tanimoto >= p/q.
 *
 * targets: n_t x 32 words, ordered by ascending ON count b.
 * refs:    n_r x 32 words with ON counts a, in any order.
 * scratch: BLOCK_TARGETS int32 values; bounds: 2 * n_r int64 values of working space.
 * Pairs are written block by block (not globally ordered), up to `capacity`.
 * Returns the total number of hits; if that exceeds `capacity` the caller
 * must call again with larger output arrays.
 */
int64_t scaf_similarity_hits(const uint64_t *targets, const int64_t *b, int64_t n_t,
                             const uint64_t *refs, const int64_t *a, int64_t n_r,
                             int64_t p, int64_t q, int32_t *scratch, int64_t *bounds,
                             int64_t *out_ref, int64_t *out_target, int64_t *out_common,
                             int64_t capacity)
{
    int64_t found = 0;
    const int64_t weight = p + q;
    /* Per reference, the contiguous target range whose ON count can reach the threshold. */
    for (int64_t j = 0; j < n_r; ++j) {
        const int64_t lo = (p * a[j] + q - 1) / q;     /* ceil(p*a/q)  */
        const int64_t hi = (q * a[j]) / p;             /* floor(q*a/p) */
        bounds[2 * j] = lower_bound(b, n_t, lo);
        bounds[2 * j + 1] = upper_bound(b, n_t, hi);
    }
    for (int64_t block = 0; block < n_t; block += BLOCK_TARGETS) {
        const int64_t block_end = block + BLOCK_TARGETS < n_t ? block + BLOCK_TARGETS : n_t;
        for (int64_t j = 0; j < n_r; ++j) {
            const int64_t start = bounds[2 * j] > block ? bounds[2 * j] : block;
            const int64_t stop = bounds[2 * j + 1] < block_end ? bounds[2 * j + 1] : block_end;
            if (stop <= start) continue;
            const int64_t aj = a[j];
            common_bits(targets + start * FP_WORDS, stop - start, refs + j * FP_WORDS, scratch);
            for (int64_t i = start; i < stop; ++i) {
                const int64_t c = scratch[i - start];
                if (weight * c >= p * (aj + b[i])) {
                    if (found < capacity) {
                        out_ref[found] = j;
                        out_target[found] = i;
                        out_common[found] = c;
                    }
                    ++found;
                }
            }
        }
    }
    return found;
}

int64_t scaf_block_targets(void) { return BLOCK_TARGETS; }

/* Common ON bits of one fingerprint with each of n others (used for small exact rescoring). */
void scaf_common_bits(const uint64_t *targets, int64_t n, const uint64_t *ref, int32_t *out)
{
    common_bits(targets, n, ref, out);
}

int scaf_kernel_abi(void) { return 2; }

/* Select a variant by name (for tests). Returns 1 if this CPU supports it, else 0 and no change. */
int scaf_kernel_use(const char *name)
{
    common_bits_fn chosen = 0;
    const char *label = 0;
    if (name[0] == 'g') { chosen = common_bits_generic; label = "generic"; }
#if defined(__x86_64__) && defined(__GNUC__)
    __builtin_cpu_init();
    if (name[0] == 'p' && __builtin_cpu_supports("popcnt")) { chosen = common_bits_popcnt; label = "popcnt"; }
    if (name[0] == 'a' && name[3] == '2' && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) {
        chosen = common_bits_avx2; label = "avx2";
    }
    if (name[0] == 'a' && name[3] == '5' && __builtin_cpu_supports("avx512vpopcntdq")
        && __builtin_cpu_supports("avx512vl")) {
        chosen = common_bits_avx512; label = "avx512vpopcntdq";
    }
#endif
    if (!chosen) return 0;
    common_bits_impl = chosen;
    variant_name = label;
    return 1;
}

/* Which instruction-set variant the scoring loop uses on this CPU. */
const char *scaf_kernel_variant(void)
{
    if (!common_bits_impl) common_bits_impl = pick_common_bits();
    return variant_name;
}
