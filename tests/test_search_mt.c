/** @file
 * @brief Checks multicore top-K search against a full-sort reference.
 *
 * Scores for the reference come from the same AVX2 kernel and the same
 * normalized inputs, so scores are identical and IDs must match exactly in
 * order. Exits nonzero on any failed check.
 */
#include "movie_search_mt.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
    #include <malloc.h>
#endif

static int failures = 0;
static long checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

static uint32_t rng_state = 987654321u;
/** Advance the deterministic fixture generator and return its next value. */
static uint32_t next_rand(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}

/* Vectors must be 32-byte aligned like the loader's buffer. */
static void* alloc32(size_t bytes) {
    bytes = (bytes + 31) & ~(size_t)31;
    if (bytes == 0)
        bytes = 32;
#if defined(_WIN32)
    return _aligned_malloc(bytes, 32);
#else
    return aligned_alloc(32, bytes);
#endif
}

/** Release storage allocated by alloc32. */
static void free32(void* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

typedef struct {
    MovieCorpus corpus;
    float* norm; /* normalized copy of every row */
} Fixture;

/**
 * Builds a synthetic corpus. distinct == 0: random rows. distinct == d > 0:
 * row i is a copy of base vector i % d, so exact score ties are guaranteed
 * (distinct == 1 makes every score identical). IDs are unique but shuffled.
 */
static int fixture_init(Fixture* f, uint32_t n, uint32_t dim, uint32_t distinct) {
    memset(f, 0, sizeof *f);
    MovieCorpus* c = &f->corpus;
    c->num_movies = n;
    c->vector_dim = dim;
    c->wiki_ids = (uint64_t*)malloc(n * sizeof(uint64_t));
    c->titles = malloc((size_t)n * MOVIE_CONTRACT_MAX_TITLE);
    c->vectors = (float*)alloc32((size_t)n * dim * sizeof(float));
    f->norm = (float*)alloc32((size_t)n * dim * sizeof(float));
    if (!c->wiki_ids || !c->titles || !c->vectors || !f->norm)
        return 0;

    float bases[8][384];
    for (uint32_t b = 0; b < 8; b++) {
        for (uint32_t d = 0; d < dim; d++)
            bases[b][d] = (float)(next_rand() % 2001) / 1000.0f - 1.0f;
        bases[b][0] += 2.0f; /* keeps every row away from zero norm */
    }
    for (uint32_t i = 0; i < n; i++) {
        float* row = c->vectors + (size_t)i * dim;
        for (uint32_t d = 0; d < dim; d++)
            row[d] = distinct ? bases[i % distinct][d]
                              : (float)(next_rand() % 2001) / 1000.0f - 1.0f;
        if (!distinct)
            row[0] += 2.0f;
        normalize_movie(row, f->norm + (size_t)i * dim, dim);
        c->wiki_ids[i] = ((uint64_t)i * 2654435761ull) % 1000003ull + 1;
        snprintf(c->titles[i], MOVIE_CONTRACT_MAX_TITLE, "Movie %u", i);
    }
    return 1;
}

/** Release the corpus arrays and normalized vectors owned by the fixture. */
static void fixture_free(Fixture* f) {
    free(f->corpus.wiki_ids);
    free(f->corpus.titles);
    free32(f->corpus.vectors);
    free32(f->norm);
}

/** Full-sort reference over identical scores. Returns the number of results. */
static size_t reference(const Fixture* f, uint32_t query, size_t k, MovieResult* ref) {
    const MovieCorpus* c = &f->corpus;
    uint32_t dim = c->vector_dim;
    size_t count = (size_t)c->num_movies - 1, n = 0;
    MovieResult* cand = (MovieResult*)malloc((count + 1) * sizeof *cand);
    MovieResult* work = (MovieResult*)malloc((count + 1) * sizeof *work);
    float* qn = (float*)malloc(dim * sizeof(float));
    size_t got = 0;
    if (cand && work && qn) {
        normalize_movie_simd(c->vectors + (size_t)query * dim, qn, dim);
        for (uint32_t i = 0; i < c->num_movies; i++) {
            if (i == query)
                continue;
            cand[n].id = c->wiki_ids[i];
            cand[n].index = i;
            cand[n].score = dot_product_simd_ymm(qn, f->norm + (size_t)i * dim, dim);
            n++;
        }
        got = select_top_k_reference(cand, count, k, work, ref);
    }
    free(cand);
    free(work);
    free(qn);
    return got;
}

/** One parity case: multicore vs full sort, exact ordered IDs and scores. */
static void check_parity(const Fixture* f, uint32_t query, size_t k, int threads, int all_tied) {
    size_t count = (size_t)f->corpus.num_movies - 1;
    size_t want_n = k < count ? k : count;
    MovieResult* ref = (MovieResult*)malloc((k + 1) * sizeof *ref);
    MovieMatch* out = (MovieMatch*)malloc((k + 1) * sizeof *out);
    CHECK(ref && out);
    if (ref && out) {
        size_t want = reference(f, query, k, ref);
        size_t got = (size_t)-1;
        int used = 0;
        MtStatus st = search_multicore(&f->corpus, query, f->norm, k, threads, out, &got, &used);
        CHECK(st == MT_OK);
        CHECK(want == want_n);
        CHECK(got == want_n);
        CHECK(used >= 1 && used <= threads);
        for (size_t i = 0; i < want && i < got; i++) {
            CHECK(out[i].id == ref[i].id);
            CHECK(out[i].score == ref[i].score);
            CHECK(out[i].title == f->corpus.titles[ref[i].index]);
            CHECK(out[i].id != f->corpus.wiki_ids[query]); /* query excluded */
        }
        if (all_tied) { /* identical scores: order must be ascending ID */
            for (size_t i = 1; i < got; i++) {
                CHECK(out[i].score == out[0].score);
                CHECK(out[i - 1].id < out[i].id);
            }
        }
    }
    free(ref);
    free(out);
}

/** Print a multicore example alongside its full-sort reference. */
static void print_walkthrough(void) {
    enum { N = 6, DIM = 8, K = 3, T = 8 };
    Fixture f;
    CandidateRange parts[T];
    MovieMatch out[K];
    MovieResult ref[K];
    size_t got = 0;
    int used = 0;
    const uint32_t query = 2;

    if (!fixture_init(&f, N, DIM, 2)) {
        CHECK(0);
        return;
    }
    printf("Worked example: %d movies (query = row %u), %d candidates, %d workers, K=%d\n",
           N, query, N - 1, T, K);
    make_even_partitions(N - 1, T, parts);
    printf("worker ranges :");
    for (int p = 0; p < T; p++)
        printf(" [%zu,%zu)", parts[p].begin, parts[p].end);
    printf("   (uneven, trailing ranges empty)\n");
    MtStatus st = search_multicore(&f.corpus, query, f.norm, K, T, out, &got, &used);
    size_t want = reference(&f, query, K, ref);
    printf("multicore top-%d:", K);
    for (size_t i = 0; i < got; i++)
        printf("  %llu(%.6f)", (unsigned long long)out[i].id, out[i].score);
    printf("\nfull-sort      :");
    for (size_t i = 0; i < want; i++)
        printf("  %llu(%.6f)", (unsigned long long)ref[i].id, ref[i].score);
    int same = (st == MT_OK && got == want);
    for (size_t i = 0; same && i < want; i++)
        same = (out[i].id == ref[i].id && out[i].score == ref[i].score);
    printf("\n%s\n\n", same ? "match: identical ordered IDs and scores" : "MISMATCH");
    CHECK(same);
    fixture_free(&f);
}

/**
 * Compare multicore and reference rankings across corpus sizes, dimensions,
 * tie patterns, and worker counts.
 */
static void test_parity_matrix(void) {
    const uint32_t movies[] = {1, 2, 3, 6, 38, 201}; /* 0, 1, 2, 5, 37, 200 candidates */
    const uint32_t dims[] = {8, 32, 384};
    const uint32_t distinct[] = {0, 3, 1};           /* near-unique, heavy ties, all tied */
    const char* names[] = {"random", "heavy-ties", "all-tied"};
    const size_t ks[] = {1, 2, 3, 10, 40, 250};      /* includes K > candidates */
    const int threads[] = {1, 2, 3, 5, 7, 8, 64};    /* includes more workers than candidates */

    for (size_t m = 0; m < 6; m++) {
        for (size_t di = 0; di < 3; di++) {
            for (size_t ti = 0; ti < 3; ti++) {
                Fixture f;
                long before = checks;
                int fails_before = failures;
                CHECK(fixture_init(&f, movies[m], dims[di], distinct[ti]));
                uint32_t n = movies[m];
                const uint32_t queries[] = {0, n / 2, n - 1};
                for (size_t qi = 0; qi < 3; qi++)
                    for (size_t ki = 0; ki < 6; ki++)
                        for (size_t hi = 0; hi < 7; hi++)
                            check_parity(&f, queries[qi], ks[ki], threads[hi], distinct[ti] == 1);
                fixture_free(&f);
                printf("%s  movies=%-3u dim=%-3u %-10s checks=%ld\n",
                       failures == fails_before ? "PASS" : "FAIL", n, dims[di], names[ti],
                       checks - before);
            }
        }
    }
}

/** Check multicore handling of a corpus containing only the query. */
static void test_empty_candidates(void) {
    Fixture f;
    MovieMatch out[4];
    size_t got = 99;
    int used = 0;
    CHECK(fixture_init(&f, 1, 32, 0)); /* only the query: zero candidates */
    for (int t = 1; t <= 64; t *= 2) {
        got = 99;
        CHECK(search_multicore(&f.corpus, 0, f.norm, 3, t, out, &got, &used) == MT_OK);
        CHECK(got == 0);
    }
    fixture_free(&f);
    printf("PASS  empty candidate set (0 candidates, 1..64 workers)\n");
}

/** Check rejection of invalid queries and non-finite candidate vectors. */
static void test_invalid_vectors(void) {
    Fixture f;
    MovieMatch out[8];
    size_t got;
    const uint32_t N = 20, DIM = 32;
    const int threads[] = {1, 3, 8, 32};
    int fails_before = failures;

    CHECK(fixture_init(&f, N, DIM, 0));
    for (size_t ti = 0; ti < 4; ti++) {
        int t = threads[ti];
        float* qrow = f.corpus.vectors + (size_t)5 * DIM;
        float saved = qrow[3];

        qrow[3] = (float)NAN; /* NaN in the query */
        got = 99;
        CHECK(search_multicore(&f.corpus, 5, f.norm, 4, t, out, &got, NULL) == MT_ERR_INVALID_VECTOR);
        CHECK(got == 0);
        qrow[3] = (float)INFINITY; /* Inf in the query */
        CHECK(search_multicore(&f.corpus, 5, f.norm, 4, t, out, &got, NULL) == MT_ERR_INVALID_VECTOR);
        qrow[3] = saved;

        float backup[32];
        memcpy(backup, qrow, sizeof backup);
        memset(qrow, 0, sizeof backup); /* zero-norm query */
        got = 99;
        CHECK(search_multicore(&f.corpus, 5, f.norm, 4, t, out, &got, NULL) == MT_ERR_INVALID_VECTOR);
        CHECK(got == 0);
        memcpy(qrow, backup, sizeof backup);

        /* A bad candidate in the first, a middle and the last position. */
        const uint32_t bad_rows[] = {0, 11, N - 1};
        for (size_t bi = 0; bi < 3; bi++) {
            float* row = f.norm + (size_t)bad_rows[bi] * DIM;
            float keep = row[7];
            row[7] = (float)NAN;
            got = 99;
            CHECK(search_multicore(&f.corpus, 5, f.norm, 4, t, out, &got, NULL) == MT_ERR_INVALID_VECTOR);
            CHECK(got == 0);
            row[7] = (float)INFINITY;
            CHECK(search_multicore(&f.corpus, 5, f.norm, 4, t, out, &got, NULL) == MT_ERR_INVALID_VECTOR);
            row[7] = keep;
        }
        /* After restoring everything the search succeeds again. */
        got = 0;
        CHECK(search_multicore(&f.corpus, 5, f.norm, 4, t, out, &got, NULL) == MT_OK);
        CHECK(got == 4);
    }
    fixture_free(&f);
    printf("%s  invalid vectors (NaN, Inf, zero-norm query; NaN/Inf candidate at start, middle, end)\n",
           failures == fails_before ? "PASS" : "FAIL");
}

/** Check that invalid multicore arguments return an error. */
static void test_bad_arguments(void) {
    Fixture f;
    MovieMatch out[4];
    size_t got = 0;
    int fails_before = failures;

    CHECK(fixture_init(&f, 10, 32, 0));
    CHECK(search_multicore(&f.corpus, 0, f.norm, 0, 2, out, &got, NULL) == MT_ERR_ARGUMENT);              /* K == 0 */
    CHECK(search_multicore(&f.corpus, 0, f.norm, 3, 0, out, &got, NULL) == MT_ERR_ARGUMENT);              /* 0 workers */
    CHECK(search_multicore(&f.corpus, 0, f.norm, 3, -2, out, &got, NULL) == MT_ERR_ARGUMENT);             /* negative */
    CHECK(search_multicore(&f.corpus, 0, f.norm, 3, MT_MAX_THREADS + 1, out, &got, NULL) == MT_ERR_ARGUMENT);
    CHECK(search_multicore(&f.corpus, 10, f.norm, 3, 2, out, &got, NULL) == MT_ERR_ARGUMENT);             /* query out of range */
    CHECK(search_multicore(&f.corpus, 0, NULL, 3, 2, out, &got, NULL) == MT_ERR_ARGUMENT);
    CHECK(search_multicore(&f.corpus, 0, f.norm, 3, 2, NULL, &got, NULL) == MT_ERR_ARGUMENT);
    CHECK(search_multicore(&f.corpus, 0, f.norm, 3, 2, out, NULL, NULL) == MT_ERR_ARGUMENT);
    CHECK(search_multicore(NULL, 0, f.norm, 3, 2, out, &got, NULL) == MT_ERR_ARGUMENT);
    fixture_free(&f);
    printf("%s  argument validation (K=0, workers 0/-2/too many, bad query, NULL pointers)\n",
           failures == fails_before ? "PASS" : "FAIL");
}

/** Run the multicore walkthrough and correctness checks. */
int main(void) {
    printf("Multicore top-K correctness (OpenMP workers + AVX2 scorer vs full sort)\n");
    printf("===================================================================\n\n");
    print_walkthrough();
    test_parity_matrix();
    test_empty_candidates();
    test_invalid_vectors();
    test_bad_arguments();

    printf("\n===================================================================\n");
    if (failures) {
        printf("FAILED: %d of %ld checks failed.\n", failures, checks);
        return 1;
    }
    printf("ALL CHECKS PASSED: %ld checks.\n", checks);
    return 0;
}
