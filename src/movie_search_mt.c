/** @file
 * @brief OpenMP multicore top-K search using the AVX2 assembly scorer.
 */
#include "movie_search_mt.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
    #include <omp.h>
#endif

const char* mt_status_to_string(MtStatus status) {
    switch (status) {
        case MT_OK:                 return "Success";
        case MT_ERR_ARGUMENT:       return "Invalid argument";
        case MT_ERR_ALLOC:          return "Memory allocation failed";
        case MT_ERR_INVALID_VECTOR: return "Invalid vector (non-finite or zero magnitude)";
        case MT_ERR_INTERNAL:       return "Internal partitioning error";
        default:                    return "Unknown error";
    }
}

/* Bit test so the check survives /fp:fast, which may fold isnan/isfinite away. */
static int is_nonfinite(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof bits);
    return (bits & 0x7F800000u) == 0x7F800000u;
}

/*
 * K-bounded heap. The root is the LOWEST-ranked retained result, so a new
 * candidate only has to beat the root to enter. Ranking comes from
 * movie_result_ranks_before (score desc, ID asc), the same rule as the
 * serial partitioned path and the full-sort reference.
 */
static void sift_up(MovieResult* h, size_t i) {
    while (i > 0) {
        size_t parent = (i - 1) / 2;
        if (!movie_result_ranks_before(&h[parent], &h[i]))
            break;
        MovieResult t = h[parent];
        h[parent] = h[i];
        h[i] = t;
        i = parent;
    }
}

static void sift_down(MovieResult* h, size_t n, size_t i) {
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, w = i; /* w = lowest-ranked of node and children */
        if (l < n && movie_result_ranks_before(&h[w], &h[l]))
            w = l;
        if (r < n && movie_result_ranks_before(&h[w], &h[r]))
            w = r;
        if (w == i)
            break;
        MovieResult t = h[w];
        h[w] = h[i];
        h[i] = t;
        i = w;
    }
}

static void heap_offer(MovieResult* h, size_t* n, size_t cap, const MovieResult* r) {
    if (*n < cap) {
        h[*n] = *r;
        sift_up(h, *n);
        (*n)++;
    } else if (cap > 0 && movie_result_ranks_before(r, &h[0])) {
        h[0] = *r;
        sift_down(h, cap, 0);
    }
}

MtStatus search_multicore(const MovieCorpus* corpus, uint32_t query,
                          const float* normalized_vectors, size_t k,
                          int num_threads, MovieMatch* out, size_t* out_count,
                          int* threads_used) {
    if (out_count)
        *out_count = 0;
    if (threads_used)
        *threads_used = 0;
    if (!corpus || !normalized_vectors || !out || !out_count || !corpus->vectors ||
        !corpus->wiki_ids || !corpus->titles || corpus->vector_dim == 0 ||
        query >= corpus->num_movies || k == 0 || num_threads < 1 ||
        num_threads > MT_MAX_THREADS)
        return MT_ERR_ARGUMENT;

    const uint32_t dim = corpus->vector_dim;
    const size_t T = (size_t)num_threads;
    const size_t count = (size_t)corpus->num_movies - 1; /* query excluded */
    const float* raw_query = corpus->vectors + (size_t)query * dim;

    /* normalize_movie requires finite components and nonzero magnitude. */
    double norm2 = 0.0;
    for (uint32_t d = 0; d < dim; d++) {
        if (is_nonfinite(raw_query[d]))
            return MT_ERR_INVALID_VECTOR;
        norm2 += (double)raw_query[d] * (double)raw_query[d];
    }
    if (!(sqrt(norm2) >= (double)MOVIE_CONTRACT_MIN_NORM))
        return MT_ERR_INVALID_VECTOR;

    MtStatus status = MT_OK;
    float* qn = (float*)malloc((size_t)dim * sizeof(float));
    CandidateRange* parts = (CandidateRange*)malloc(T * sizeof(*parts));
    size_t* caps = (size_t*)calloc(T, sizeof(size_t));
    size_t* offs = (size_t*)calloc(T, sizeof(size_t));
    size_t* kept = (size_t*)calloc(T, sizeof(size_t));
    int* bad = (int*)calloc(T, sizeof(int));
    MovieResult* store = NULL;
    if (!qn || !parts || !caps || !offs || !kept || !bad) {
        status = MT_ERR_ALLOC;
        goto done;
    }

    if (make_even_partitions(count, T, parts) != T || !partitions_are_valid(count, parts, T)) {
        status = MT_ERR_INTERNAL;
        goto done;
    }

    /* Each range owns min(K, range size) slots, so the total never exceeds count. */
    size_t total = 0;
    for (size_t p = 0; p < T; p++) {
        size_t size = parts[p].end - parts[p].begin;
        caps[p] = size < k ? size : k;
        offs[p] = total;
        total += caps[p];
    }
    store = (MovieResult*)malloc((total ? total : 1) * sizeof(MovieResult));
    if (!store) {
        status = MT_ERR_ALLOC;
        goto done;
    }

    normalize_movie(raw_query, qn, dim);

    int actual_threads = 1;
    #pragma omp parallel num_threads(num_threads)
    {
        #pragma omp single
        {
#ifdef _OPENMP
            actual_threads = omp_get_num_threads();
#endif
        }
        /* One iteration per range, so all ranges run even with a smaller team. */
        #pragma omp for schedule(static, 1)
        for (int p = 0; p < num_threads; p++) {
            MovieResult* heap = store + offs[p];
            size_t n = 0;
            int invalid = 0;
            for (size_t c = parts[p].begin; c < parts[p].end; c++) {
                uint32_t i = (uint32_t)(c < query ? c : c + 1); /* skip the query row */
                float score = dot_product_simd_ymm(qn, normalized_vectors + (size_t)i * dim, dim);
                if (is_nonfinite(score)) {
                    invalid = 1;
                    break;
                }
                MovieResult r;
                r.id = corpus->wiki_ids[i];
                r.index = i;
                r.score = score;
                heap_offer(heap, &n, caps[p], &r);
            }
            kept[p] = n;
            bad[p] = invalid;
        }
    }
    if (threads_used)
        *threads_used = actual_threads;

    for (size_t p = 0; p < T; p++) {
        if (bad[p]) {
            status = MT_ERR_INVALID_VECTOR;
            goto done;
        }
    }

    /* Sequential merge: compact the retained results, then sort them once. */
    size_t merged = 0;
    for (size_t p = 0; p < T; p++) {
        if (offs[p] != merged)
            memmove(store + merged, store + offs[p], kept[p] * sizeof(MovieResult));
        merged += kept[p];
    }
    sort_movie_results(store, merged);

    size_t n_out = merged < k ? merged : k;
    for (size_t i = 0; i < n_out; i++) {
        out[i].id = store[i].id;
        out[i].title = corpus->titles[store[i].index];
        out[i].score = store[i].score;
    }
    *out_count = n_out;

done:
    free(store);
    free(bad);
    free(kept);
    free(offs);
    free(caps);
    free(parts);
    free(qn);
    return status;
}
