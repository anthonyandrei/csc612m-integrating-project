; =============================================================================
; Single-Thread 256-Bit AVX2 SIMD Vector Normalization Kernel (Issue #15)
; CSC612M: Advanced Computer Architecture, De La Salle University
;
; Normalizes a single-precision float vector to unit length using 256-bit AVX2
; registers and overflow-safe 3-pass max-abs scaling (matching scalar
; normalize_movie):
;   Pass 1: scale = max_i |raw[i]|
;   Pass 2: sum   = sum_i (raw[i] / scale)^2,  inv_norm = 1.0f / sqrt(sum)
;   Pass 3: normalized[i] = (raw[i] / scale) * inv_norm
;
; Handles dimensions smaller than 8, arbitrary leftover components via scalar
; remainder loops, extreme finite values (e.g. FLT_MAX), and in-place
; normalization (raw == normalized).
;
; Uses only volatile registers on both Windows x64 and System V AMD64 ABIs
; (RAX, R10, arg registers, and YMM0..YMM5).
;
; C prototype:
;   void normalize_movie_simd(const float* raw, float* normalized, uint32_t dim);
;
; ABI Parameter Mapping:
;   Windows x64: RCX = raw, RDX = normalized, R8D = dim
;   System V:    RDI = raw, RSI = normalized, EDX = dim
; =============================================================================

default rel

section .rodata
align 4
abs_mask_scalar: dd 0x7FFFFFFF
one_scalar:      dd 0x3F800000      ; 1.0f

section .text
global normalize_movie_simd
global _normalize_movie_simd

%ifidn __OUTPUT_FORMAT__, win64
    %define PTR_RAW   rcx
    %define PTR_NORM  rdx
    %define DIM_REG   r8d
%else
    %define PTR_RAW   rdi
    %define PTR_NORM  rsi
    %define DIM_REG   edx
%endif

normalize_movie_simd:
_normalize_movie_simd:
    ; 1. Null pointer and boundary verification
    test DIM_REG, DIM_REG
    jle .done
    test PTR_RAW, PTR_RAW
    jz .done
    test PTR_NORM, PTR_NORM
    jz .done

    ; 2. Compute 8-float vector batch limit: r10d = (dim / 8) * 8
    mov r10d, DIM_REG
    shr r10d, 3
    shl r10d, 3

    ; =========================================================================
    ; Pass 1: scale = max_i |raw[i]|
    ; =========================================================================
    vbroadcastss ymm5, [rel abs_mask_scalar]
    vxorps ymm4, ymm4, ymm4             ; ymm4 = running max-abs vector
    xor eax, eax

.max_batch_loop:
    cmp eax, r10d
    jge .reduce_max

    vmovups ymm0, [PTR_RAW + rax * 4]
    vandps ymm0, ymm0, ymm5
    vmaxps ymm4, ymm4, ymm0

    add eax, 8
    jmp .max_batch_loop

.reduce_max:
    ; Horizontal max across 8 lanes of ymm4 -> xmm4[0]
    vextractf128 xmm3, ymm4, 1
    vmaxps xmm4, xmm4, xmm3             ; 4 lanes
    vpermilps xmm3, xmm4, 0x0E          ; lanes 2,3 -> 0,1
    vmaxps xmm4, xmm4, xmm3             ; 2 lanes
    vpermilps xmm3, xmm4, 0x01          ; lane 1 -> 0
    vmaxss xmm4, xmm4, xmm3             ; xmm4[0] = max of vector batches

.max_rem_loop:
    cmp eax, DIM_REG
    jge .check_scale

    vmovss xmm0, [PTR_RAW + rax * 4]
    vandps xmm0, xmm0, xmm5
    vmaxss xmm4, xmm4, xmm0

    inc eax
    jmp .max_rem_loop

.check_scale:
    ; Guard against all-zero vectors
    vxorps xmm0, xmm0, xmm0
    vucomiss xmm4, xmm0
    je .done

    ; Broadcast scale into ymm5 (all 8 lanes = scale)
    vbroadcastss ymm5, xmm4

    ; =========================================================================
    ; Pass 2: sum = sum_i (raw[i] / scale)^2, then inv_norm = 1.0f / sqrt(sum)
    ; =========================================================================
    vxorps ymm4, ymm4, ymm4             ; ymm4 = sum-of-squares accumulator
    xor eax, eax

.sum_batch_loop:
    cmp eax, r10d
    jge .reduce_sum

    vmovups ymm0, [PTR_RAW + rax * 4]
    vdivps ymm0, ymm0, ymm5
    vmulps ymm0, ymm0, ymm0
    vaddps ymm4, ymm4, ymm0

    add eax, 8
    jmp .sum_batch_loop

.reduce_sum:
    ; Horizontal sum across 8 lanes of ymm4 -> xmm4[0]
    vextractf128 xmm3, ymm4, 1
    vaddps xmm4, xmm4, xmm3
    vhaddps xmm4, xmm4, xmm4
    vhaddps xmm4, xmm4, xmm4

.sum_rem_loop:
    cmp eax, DIM_REG
    jge .compute_inv_norm

    vmovss xmm0, [PTR_RAW + rax * 4]
    vdivss xmm0, xmm0, xmm5
    vmulss xmm0, xmm0, xmm0
    vaddss xmm4, xmm4, xmm0

    inc eax
    jmp .sum_rem_loop

.compute_inv_norm:
    ; norm = sqrt(sum) is in [1, sqrt(dim)], so 1.0f / norm is always finite
    vsqrtss xmm3, xmm4, xmm4
    vmovss xmm1, [rel one_scalar]
    vdivss xmm3, xmm1, xmm3
    vbroadcastss ymm3, xmm3             ; ymm3 = inv_norm in all 8 lanes

    ; =========================================================================
    ; Pass 3: normalized[i] = (raw[i] / scale) * inv_norm
    ; =========================================================================
    xor eax, eax

.norm_batch_loop:
    cmp eax, r10d
    jge .norm_rem_loop

    vmovups ymm0, [PTR_RAW + rax * 4]
    vdivps ymm0, ymm0, ymm5
    vmulps ymm0, ymm0, ymm3
    vmovups [PTR_NORM + rax * 4], ymm0

    add eax, 8
    jmp .norm_batch_loop

.norm_rem_loop:
    cmp eax, DIM_REG
    jge .done

    vmovss xmm0, [PTR_RAW + rax * 4]
    vdivss xmm0, xmm0, xmm5
    vmulss xmm0, xmm0, xmm3
    vmovss [PTR_NORM + rax * 4], xmm0

    inc eax
    jmp .norm_rem_loop

.done:
    vzeroupper
    ret
