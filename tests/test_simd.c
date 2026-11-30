#include "movie_contract.h"
#include "movie_loader.h"
#include "movie_search.h"
#include "simd_support.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] Line %d: Assertion '%s' failed!\n", __LINE__, #cond); \
        return 1; \
    } \
} while (0)

/* Documented single-precision tolerance vs independent double-precision reference. */
#define SCORE_TOLERANCE 1e-5

/* Independent reference dot product in double precision */
static double reference_dot(const float* a, const float* b, uint32_t dim) {
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        sum += (double)a[i] * (double)b[i];
    }
    return sum;
}

/* Independent reference vector normalization in double precision (overflow-safe) */
static void reference_normalize(const float* raw, double* out, uint32_t dim) {
    double scale = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        double v = fabs((double)raw[i]);
        if (v > scale) scale = v;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        double v = (double)raw[i] / scale;
        sum += v * v;
    }
    double norm = sqrt(sum);
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = ((double)raw[i] / scale) / norm;
    }
}

/* Independent reference cosine similarity directly from raw vectors in double precision */
static double reference_cosine(const float* a, const float* b, uint32_t dim) {
    double* na = (double*)malloc(dim * sizeof(double));
    double* nb = (double*)malloc(dim * sizeof(double));
    if (!na || !nb) {
        free(na);
        free(nb);
        return NAN;
    }
    reference_normalize(a, na, dim);
    reference_normalize(b, nb, dim);
    double dot = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        dot += na[i] * nb[i];
    }
    free(na);
    free(nb);
    return dot;
}

/** Check dot products for orthogonal, collinear, and opposite vectors. */
static int test_known_vectors(void) {
    float a[8] = {1, 0, 0, 0, 0, 0, 0, 0};
    float b[8] = {0, 1, 0, 0, 0, 0, 0, 0};
    float c[8] = {-1, 0, 0, 0, 0, 0, 0, 0};

    float dot_ortho = dot_product_simd_ymm(a, b, 8);
    CHECK(fabsf(dot_ortho - 0.0f) < SCORE_TOLERANCE);

    float dot_ident = dot_product_simd_ymm(a, a, 8);
    CHECK(fabsf(dot_ident - 1.0f) < SCORE_TOLERANCE);

    float dot_opp = dot_product_simd_ymm(a, c, 8);
    CHECK(fabsf(dot_opp - (-1.0f)) < SCORE_TOLERANCE);

    printf("  [PASS] test_known_vectors (orthogonal, collinear, opposite)\n");
    return 0;
}

/** Compare SIMD dot products with a double-precision reference across remainder sizes. */
static int test_remainder_dimensions(void) {
    static const uint32_t test_dims[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 383, 384, 385};
    size_t num_tests = sizeof(test_dims) / sizeof(test_dims[0]);

    for (size_t t = 0; t < num_tests; t++) {
        uint32_t dim = test_dims[t];
        if (dim == 0) {
            float zero_res = dot_product_simd_ymm(NULL, NULL, 0);
            CHECK(zero_res == 0.0f);
            continue;
        }

        float* va = (float*)malloc(dim * sizeof(float));
        float* vb = (float*)malloc(dim * sizeof(float));
        CHECK(va && vb);

        for (uint32_t i = 0; i < dim; i++) {
            va[i] = (float)sin((double)i * 0.17 + 0.5);
            vb[i] = (float)cos((double)i * 0.23 + 0.1);
        }

        double ref = reference_dot(va, vb, dim);
        float simd = dot_product_simd_ymm(va, vb, dim);

        CHECK(fabs((double)simd - ref) < (double)SCORE_TOLERANCE * (1.0 + (double)dim * 0.001));

        free(va);
        free(vb);
    }
    printf("  [PASS] test_remainder_dimensions (all remainder sizes match double-precision reference)\n");
    return 0;
}

/** Check SIMD normalization on known vectors, large values, and in-place buffers. */
static int test_simd_normalization_known_and_extremes(void) {
    /* Small remainder vector (dim = 3) */
    float v3[3] = {3.0f, -4.0f, 0.0f};
    float out3[3] = {0};
    normalize_movie_simd(v3, out3, 3);
    CHECK(fabsf(out3[0] - 0.6f) < SCORE_TOLERANCE);
    CHECK(fabsf(out3[1] - (-0.8f)) < SCORE_TOLERANCE);
    CHECK(fabsf(out3[2] - 0.0f) < SCORE_TOLERANCE);

    /* In-place normalization (raw == normalized) on AVX2 + remainder (dim = 11) */
    float inplace[11] = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f, 9.0f, -10.0f, 11.0f};
    double ref11[11];
    reference_normalize(inplace, ref11, 11);
    normalize_movie_simd(inplace, inplace, 11);
    for (int i = 0; i < 11; i++) {
        CHECK(isfinite(inplace[i]));
        CHECK(fabs((double)inplace[i] - ref11[i]) < SCORE_TOLERANCE);
    }

    /* Extreme values (FLT_MAX) across AVX2 batch and remainder lanes (dim = 10) */
    float large[10] = {FLT_MAX, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, FLT_MAX, 0.0f};
    float large_out[10];
    double large_ref[10];
    reference_normalize(large, large_ref, 10);
    normalize_movie_simd(large, large_out, 10);
    for (int i = 0; i < 10; i++) {
        CHECK(isfinite(large_out[i]));
        CHECK(fabs((double)large_out[i] - large_ref[i]) < SCORE_TOLERANCE);
    }

    /* Defensive null/zero-dim guards */
    normalize_movie_simd(NULL, NULL, 0);
    normalize_movie_simd(v3, out3, 0);

    printf("  [PASS] test_simd_normalization_known_and_extremes (known, in-place, FLT_MAX)\n");
    return 0;
}

/** Compare SIMD normalization with the reference across remainder sizes. */
static int test_simd_normalization_remainder_dimensions(void) {
    static const uint32_t test_dims[] = {1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 383, 384, 385};
    size_t num_tests = sizeof(test_dims) / sizeof(test_dims[0]);

    for (size_t t = 0; t < num_tests; t++) {
        uint32_t dim = test_dims[t];
        float* raw = (float*)malloc(dim * sizeof(float));
        float* simd_out = (float*)malloc(dim * sizeof(float));
        double* ref_out = (double*)malloc(dim * sizeof(double));
        CHECK(raw && simd_out && ref_out);

        for (uint32_t i = 0; i < dim; i++) {
            raw[i] = (float)sin((double)i * 0.31 + 0.7) * 100.0f;
        }

        reference_normalize(raw, ref_out, dim);
        normalize_movie_simd(raw, simd_out, dim);

        double norm_sq = 0.0;
        for (uint32_t i = 0; i < dim; i++) {
            CHECK(isfinite(simd_out[i]));
            CHECK(fabs((double)simd_out[i] - ref_out[i]) < SCORE_TOLERANCE);
            norm_sq += (double)simd_out[i] * (double)simd_out[i];
        }
        CHECK(fabs(sqrt(norm_sq) - 1.0) < SCORE_TOLERANCE);

        free(raw);
        free(simd_out);
        free(ref_out);
    }
    printf("  [PASS] test_simd_normalization_remainder_dimensions (all remainder sizes match double-precision reference)\n");
    return 0;
}

/**
 * Compare scalar and SIMD scores on the sample corpus against the double-
 * precision reference.
 */
static int test_sample_corpus_parity(void) {
    MovieCorpus* corpus = NULL;
    CorpusStatus status = load_movie_corpus("data/sample_movies.bin", 0, &corpus);
    CHECK(status == CORPUS_OK);
    CHECK(corpus->num_movies > 1);

    uint32_t dim = corpus->vector_dim;
    float* scalar_a = (float*)malloc(dim * sizeof(float));
    float* scalar_b = (float*)malloc(dim * sizeof(float));
    float* simd_a = (float*)malloc(dim * sizeof(float));
    float* simd_b = (float*)malloc(dim * sizeof(float));
    CHECK(scalar_a && scalar_b && simd_a && simd_b);

    for (uint32_t i = 0; i < corpus->num_movies; i++) {
        const float* raw_i = corpus->vectors + (size_t)i * dim;
        normalize_movie(raw_i, scalar_a, dim);
        normalize_movie_simd(raw_i, simd_a, dim);
        for (uint32_t j = 0; j < corpus->num_movies; j++) {
            const float* raw_j = corpus->vectors + (size_t)j * dim;
            normalize_movie(raw_j, scalar_b, dim);
            normalize_movie_simd(raw_j, simd_b, dim);

            /* Scalar C dot product on scalar-normalized vectors */
            float scalar_dot = 0.0f;
            for (uint32_t d = 0; d < dim; d++) {
                scalar_dot += scalar_a[d] * scalar_b[d];
            }

            /* NASM SIMD dot product on SIMD-normalized vectors */
            float simd_dot = dot_product_simd_ymm(simd_a, simd_b, dim);

            /* Independent double-precision cosine reference from raw vectors */
            double ref_cos = reference_cosine(raw_i, raw_j, dim);

            CHECK(fabsf(scalar_dot - simd_dot) < SCORE_TOLERANCE);
            CHECK(fabs((double)simd_dot - ref_cos) < SCORE_TOLERANCE);
        }
    }

    free(scalar_a);
    free(scalar_b);
    free(simd_a);
    free(simd_b);
    free_movie_corpus(corpus);
    printf("  [PASS] test_sample_corpus_parity (SIMD normalization + SIMD scoring match scalar and double-precision reference)\n");
    return 0;
}

/** Run the SIMD kernel checks after reporting host capabilities. */
int main(void) {
    printf("=========================================================\n");
    printf(" Single-Thread SIMD Kernel Verification Suite\n");
    printf("=========================================================\n");

    SIMDCapabilities caps;
    detect_simd_capabilities(&caps);
    print_simd_capabilities(&caps);

    if (test_known_vectors() != 0) return 1;
    if (test_remainder_dimensions() != 0) return 1;
    if (test_simd_normalization_known_and_extremes() != 0) return 1;
    if (test_simd_normalization_remainder_dimensions() != 0) return 1;
    if (test_sample_corpus_parity() != 0) return 1;

    printf("\n=========================================================\n");
    printf(" ALL SIMD TESTS PASSED: 100%% precision & parity verified.\n");
    printf("=========================================================\n");
    return 0;
}
