# The scalar flags below target clang; still allow an explicit CC override.
ifeq ($(origin CC),default)
    CC = clang
endif
CFLAGS ?= -Wall -Wextra -pedantic -std=c11 -Iinclude -O2
# MSVC-target clang (Visual Studio) has no libm; the math functions live in the CRT.
ifneq ($(findstring msvc,$(shell $(CC) -dumpmachine 2>/dev/null)),)
    LDFLAGS ?=
else
    LDFLAGS ?= -lm
endif

# Cross-platform Python detection (Windows vs Unix/macOS)
ifeq ($(OS),Windows_NT)
    PYTHON ?= .venv/Scripts/python.exe
    ifeq ($(wildcard $(PYTHON)),)
        PYTHON = python
    endif
else
    PYTHON ?= .venv/bin/python
    ifeq ($(wildcard $(PYTHON)),)
        PYTHON = python3
    endif
endif

HEADERS = include/movie_contract.h include/movie_loader.h include/movie_search.h include/movie_search_mt.h include/simd_support.h
SRC = src/movie_loader.c
TEST_SRC = tests/test_loader.c
TEST_BIN = tests/test_loader
# Windows needs an explicit .exe: test_search.c launches tests\movie_search.exe by name,
# and MSVC-target clang does not append the extension itself.
ifeq ($(OS),Windows_NT)
    EXE = .exe
endif
SEARCH_BIN = tests/movie_search$(EXE)
SEARCH_TEST_BIN = tests/test_search
SIMD_SUPPORT_BIN = tests/test_simd_support
SIMD_TEST_BIN = tests/test_simd
PARTITION_TEST_BIN = tests/test_partition
# Keep the benchmark scalar even when optimization is enabled (flag names differ by compiler).
ifneq ($(findstring clang,$(CC)),)
    SCALAR_FLAGS ?= -fno-vectorize -fno-slp-vectorize -ffp-contract=off
else
    SCALAR_FLAGS ?= -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off
endif

# OpenMP for the multicore search. Override if your compiler needs another spelling
# (e.g. OMP_FLAGS=-fopenmp=libomp), or use OMP_FLAGS= for a single-threaded build.
OMP_FLAGS ?= -fopenmp
MT_TEST_BIN = tests/test_search_mt
# Defaults for `make multicore-demo`.
MT_CORPUS ?= data/sample_movies.bin
MT_QUERY ?= 30007
MT_K ?= 5
MT_THREADS ?= 4

VERIFY_SRC = src/verify_corpus.c
VERIFY_BIN = verify_corpus

# NASM and Assembly Configuration
ASM ?= nasm
ifeq ($(OS),Windows_NT)
    ASM_FORMAT = win64
    OBJ_EXT = obj
else
    UNAME_S := $(shell uname -s)
    ifeq ($(UNAME_S),Darwin)
        ASM_FORMAT = macho64
    else
        ASM_FORMAT = elf64
    endif
    OBJ_EXT = o
endif

# Link the NASM SIMD kernels on x86-64 hosts; other hosts use the C fallbacks in movie_search.c.
ifeq ($(OS),Windows_NT)
    ASM_OBJ = src/dot_simd_x64.$(OBJ_EXT) src/normalize_simd_x64.$(OBJ_EXT)
else ifneq ($(filter x86_64 amd64,$(shell uname -m)),)
    ASM_OBJ = src/dot_simd_x64.$(OBJ_EXT) src/normalize_simd_x64.$(OBJ_EXT)
endif

.PHONY: all sample-data test test-loader test-search test-simd-support test-simd test-partition test-search-mt multicore-demo \
        profile-plots prepare-full verify-full full-demo generate-synthetic run-synthetic test-synthetic clean help

all: $(SEARCH_BIN)

# Step 1 & 2: Profile plot lengths across full CMU corpus
profile-plots:
	$(PYTHON) scripts/profile_plot_lengths.py

# Step 4: Generate small reproducible sample binary corpus (MVE1 contract)
sample-data:
	$(PYTHON) scripts/prepare_sample_vectors.py

# Step 5: Compile and run C loader validation test suite
test-loader: $(TEST_BIN)
	./$(TEST_BIN)

test: test-loader test-search test-simd-support test-simd test-partition test-search-mt

test-search: $(SEARCH_BIN) $(SEARCH_TEST_BIN)
	./$(SEARCH_TEST_BIN)

test-simd-support: $(SIMD_SUPPORT_BIN)
	./$(SIMD_SUPPORT_BIN)

test-simd: $(SIMD_TEST_BIN)
	./$(SIMD_TEST_BIN)

test-partition: $(PARTITION_TEST_BIN)
	./$(PARTITION_TEST_BIN)

# Multicore search checks against the full-sort reference (nonzero exit on any mismatch).
test-search-mt: $(MT_TEST_BIN)
	./$(MT_TEST_BIN)

# Runs the multicore example and the correctness suite, saving both outputs under results/.
# A failing run keeps its saved output and fails the target.
multicore-demo: $(SEARCH_BIN) $(MT_TEST_BIN)
	@mkdir -p results
	@./$(SEARCH_BIN) $(MT_CORPUS) $(MT_QUERY) $(MT_K) multicore $(MT_THREADS) > results/multicore_example.txt 2>&1; \
	 status=$$?; cat results/multicore_example.txt; \
	 if [ $$status -ne 0 ]; then exit $$status; fi
	@./$(MT_TEST_BIN) > results/multicore_correctness.txt 2>&1; \
	 status=$$?; cat results/multicore_correctness.txt; exit $$status

src/dot_simd_x64.$(OBJ_EXT): src/dot_simd_x64.asm
	$(ASM) -f $(ASM_FORMAT) src/dot_simd_x64.asm -o $@

src/normalize_simd_x64.$(OBJ_EXT): src/normalize_simd_x64.asm
	$(ASM) -f $(ASM_FORMAT) src/normalize_simd_x64.asm -o $@

$(SEARCH_BIN): $(SRC) src/movie_search.c src/movie_search_mt.c src/simd_support.c src/main.c $(ASM_OBJ) $(HEADERS)
	$(CC) $(CFLAGS) $(SCALAR_FLAGS) $(OMP_FLAGS) $(SRC) src/movie_search.c src/movie_search_mt.c src/simd_support.c src/main.c $(ASM_OBJ) -o $(SEARCH_BIN) $(LDFLAGS)

# Rebuild when source OR headers change
$(TEST_BIN): $(SRC) $(TEST_SRC) $(HEADERS)
	$(CC) $(CFLAGS) $(SRC) $(TEST_SRC) -o $(TEST_BIN) $(LDFLAGS)

$(SEARCH_TEST_BIN): tests/test_search.c include/movie_contract.h
	$(CC) $(CFLAGS) tests/test_search.c -o $(SEARCH_TEST_BIN) $(LDFLAGS)

$(SIMD_SUPPORT_BIN): tests/test_simd_support.c src/simd_support.c $(HEADERS)
	$(CC) $(CFLAGS) tests/test_simd_support.c src/simd_support.c -o $(SIMD_SUPPORT_BIN) $(LDFLAGS)

$(SIMD_TEST_BIN): tests/test_simd.c $(SRC) src/movie_search.c src/simd_support.c $(ASM_OBJ) $(HEADERS)
	$(CC) $(CFLAGS) tests/test_simd.c $(SRC) src/movie_search.c src/simd_support.c $(ASM_OBJ) -o $(SIMD_TEST_BIN) $(LDFLAGS)

$(PARTITION_TEST_BIN): tests/test_partition.c src/movie_search.c $(HEADERS)
	$(CC) $(CFLAGS) tests/test_partition.c src/movie_search.c -o $(PARTITION_TEST_BIN) $(LDFLAGS)

$(MT_TEST_BIN): tests/test_search_mt.c src/movie_search.c src/movie_search_mt.c src/simd_support.c $(ASM_OBJ) $(HEADERS)
	$(CC) $(CFLAGS) $(OMP_FLAGS) tests/test_search_mt.c src/movie_search.c src/movie_search_mt.c src/simd_support.c $(ASM_OBJ) -o $(MT_TEST_BIN) $(LDFLAGS)

# Full-Corpus Additions

# Compile the C cross-validator
$(VERIFY_BIN): $(VERIFY_SRC) $(SRC) $(HEADERS)
	$(CC) $(CFLAGS) $(VERIFY_SRC) $(SRC) -o $(VERIFY_BIN) $(LDFLAGS)

# Generate the full binary, manifest, and rejection report
prepare-full:
	$(PYTHON) scripts/prepare_full_vectors.py

# Validate the binary against the manifest count using C
verify-full: verify_corpus
	@EXPECTED=$$($(PYTHON) -c "import json;print(json.load(open('data/reports/manifest.json'))['output']['num_movies'])") ; \
	./$(VERIFY_BIN) data/full_movies.bin $$EXPECTED

full-demo: prepare-full verify-full
	@echo "========================================================="
	@echo " SUCCESS: Full corpus generated and C-verified."
	@echo "========================================================="

# End of Full-Corpus Additions

# Synthetic Workload Benchmarks (Issue #17 — separate from real-movie runs)
generate-synthetic:
	$(PYTHON) scripts/generate_synthetic_workloads.py

run-synthetic: $(SEARCH_BIN)
	$(PYTHON) scripts/run_synthetic_benchmarks.py --binary $(SEARCH_BIN)

test-synthetic: $(SEARCH_BIN)
	$(PYTHON) scripts/test_synthetic_workloads.py --binary $(SEARCH_BIN)

clean:
	rm -f $(TEST_BIN) $(SEARCH_BIN) $(SEARCH_TEST_BIN) $(SIMD_TEST_BIN) $(SIMD_SUPPORT_BIN) $(PARTITION_TEST_BIN) $(MT_TEST_BIN) $(VERIFY_BIN) $(TEST_BIN).exe $(SEARCH_BIN).exe $(SEARCH_TEST_BIN).exe $(SIMD_TEST_BIN).exe $(SIMD_SUPPORT_BIN).exe $(PARTITION_TEST_BIN).exe $(MT_TEST_BIN).exe $(VERIFY_BIN).exe *.o src/*.o src/*.obj tests/*.o data/temp_test_*.bin

help:
	@echo "Available make targets:"
	@echo "  make test           - Run loader and search checks"
	@echo "  make test-search    - Run search correctness checks"
	@echo "  make test-partition - Run partitioned top-K checks against the full-sort reference"
	@echo "  make test-search-mt - Run multicore top-K checks against the full-sort reference"
	@echo "  make multicore-demo - Run the multicore example + checks, saving outputs to results/"
	@echo "  make test-loader    - Compile and run the C loader validation suite"
	@echo "  make sample-data    - Generate data/sample_movies.bin via Python offline script"
	@echo "  make profile-plots  - Profile CMU plot lengths against Sentence-BERT limit"
	@echo "  make verify_corpus  - Build the C cross-validator for full_movies.bin"
	@echo "  make prepare-full   - Run full-corpus preparation pipeline"
	@echo "  make verify-full    - Validate full_movies.bin against manifest"
	@echo "  make full-demo      - prepare-full + verify-full (Week 10 demo)"
	@echo "  make generate-synthetic - Generate reproducible synthetic MVE1 datasets (Issue #17)"
	@echo "  make run-synthetic      - Run synthetic benchmark sweeps (separate from real-movie runs)"
	@echo "  make test-synthetic     - Verify synthetic determinism, reuse, sweeps, and dim=385 remainder"
	@echo "  make clean          - Remove compiled binaries and test artifacts"