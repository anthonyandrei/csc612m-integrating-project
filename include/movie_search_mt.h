#ifndef MOVIE_SEARCH_MT_H
#define MOVIE_SEARCH_MT_H
#include "movie_search.h"

/** Largest worker count accepted by search_multicore. */
#define MT_MAX_THREADS 4096

/** One ranked result: movie ID, title (points into the corpus) and score. */
typedef struct {
    uint64_t id;
    const char* title;
    float score;
} MovieMatch;

typedef enum {
    MT_OK = 0,
    MT_ERR_ARGUMENT = 1,       /**< Bad pointer, K, worker count, or query index. */
    MT_ERR_ALLOC = 2,          /**< Allocation failed. */
    MT_ERR_INVALID_VECTOR = 3, /**< Query is non-finite or ~zero norm, or a score is non-finite. */
    MT_ERR_INTERNAL = 4        /**< Partitioning produced an invalid layout. */
} MtStatus;

/** Human-readable description of an MtStatus. */
const char* mt_status_to_string(MtStatus status);

/**
 * Multicore top-K search for one query movie.
 *
 * Normalizes the query with normalize_movie, splits the N - 1 candidates
 * (the query is excluded) into num_threads contiguous ranges, and scores each
 * range with dot_product_simd_ymm. Every range keeps a local K-bounded heap
 * (ranking: score descending, then movie ID ascending). The heaps are then
 * merged and sorted sequentially, and the first min(K, N - 1) results are
 * written to out.
 *
 * Everything from query normalization through the final sort happens inside
 * this call, so timing the call times scoring, selection, thread
 * coordination and merging.
 *
 * Every range is processed even if the OpenMP runtime grants fewer threads
 * than requested, so the result never depends on the team size.
 *
 * @param corpus              Loaded corpus (raw vectors, IDs, titles).
 * @param query               Corpus index of the query movie.
 * @param normalized_vectors  Unit-length candidate vectors, num_movies * vector_dim
 *                            floats, laid out like corpus->vectors. The query's row is ignored.
 * @param k                   Number of results wanted, at least 1.
 * @param num_threads         Worker/range count, 1..MT_MAX_THREADS.
 * @param out                 Room for k entries.
 * @param out_count           Receives the number of entries written.
 * @param threads_used        Optional; receives the OpenMP team size actually used.
 * @return MT_OK, or an error code; on error *out_count is 0.
 */
MtStatus search_multicore(const MovieCorpus* corpus, uint32_t query,
                          const float* normalized_vectors, size_t k,
                          int num_threads, MovieMatch* out, size_t* out_count,
                          int* threads_used);

#endif
