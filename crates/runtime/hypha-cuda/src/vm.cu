// hy_vm_run: the Tier-0 interpreter on the GPU. One lane per thread.
// ASCII comments only: nvcc/cl decode source as the console codepage, and a
// stray multibyte sequence can eat the following line.
#include <cstdint>

typedef unsigned int u32;
typedef int i32;
typedef unsigned char u8;
typedef unsigned long long u64;

#define NULL_TRAP 0u
#define TRAP_DIV0 1u
#define TRAP_OOB 2u
#define TRAP_PC 3u
#define TRAP_STEP 4u
#define TRAP_DIVERGE 6u

__device__ __forceinline__ u64 gtimer() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ u32 rop(u32 w)  { return w >> 26; }
__device__ __forceinline__ u32 rdst(u32 w) { return (w >> 21) & 31u; }
__device__ __forceinline__ u32 ra(u32 w)   { return (w >> 16) & 31u; }
__device__ __forceinline__ u32 rb(u32 w)   { return (w >> 11) & 31u; }
__device__ __forceinline__ i32 rimm(u32 w) { return (i32)(short)(w & 0xFFFFu); }
__device__ __forceinline__ u32 roff(u32 w) { u32 v = w & 0xFFFu; return (v & 0x800u) ? (v | 0xFFFFF000u) : v; }

extern "C" __global__ void hy_vm_run(
    const u32* __restrict__ code, u32 code_len,
    const u32* __restrict__ consts,
    const u32* __restrict__ jump,
    u32 entry_pc,
    u8* arena, u32 arena_len,
    u32 lanes,
    u64 step_limit, u64 deadline_ns,
    u32* __restrict__ traps,
    u32* __restrict__ rets,
    u64* __restrict__ instrs,
    u32* __restrict__ logbuf, u32 log_cap, u32* __restrict__ log_len)
{
    u32 lane = blockIdx.x * blockDim.x + threadIdx.x;
    bool alive = (lane < lanes);

    u32 r[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) r[i] = 0u;

    bool aux = false;
    u32 pc = entry_pc;
    u64 n = 0;
    u32 trap = NULL_TRAP;
    u32 ret = 0;
    u64 dl = gtimer() + deadline_ns;

    u32 mymask = 0xFFFFFFFFu;
    for (;;) {
        u32 any_alive = __any_sync(mymask, alive);
        if (!any_alive) break;

        u32 op_now = 0xFFFFFFFFu;
        if (alive && pc < code_len) op_now = code[pc] >> 26u;
        bool is_cross = alive && (op_now == 0x36u || op_now == 0x37u || op_now == 0x38u);
        u32 cm = __ballot_sync(mymask, is_cross);
        if (cm != 0u) {
            u32 leader = (u32)__ffs((int)cm) - 1u;
            u32 ref_pc = __shfl_sync(mymask, pc, (int)leader);
            bool bad = alive && (pc != ref_pc || !is_cross);
            u32 bm = __ballot_sync(mymask, bad);
            if (bm != 0u) {
                if (alive) { trap = TRAP_DIVERGE; alive = false; }
                continue;
            }
            u32 w2 = code[ref_pc];
            u32 d2 = rdst(w2);
            u32 a2 = ra(w2);
            u32 o2 = rop(w2);
            u32 lid = lane & 31u;
            u32 au = (alive && aux) ? 1u : 0u;
            u32 va = alive ? r[a2] : 0u;
            u32 res = 0u;
            if (o2 == 0x38u) {
                u32 bits = 0u;
                for (u32 i = 0; i < 32u; i++) bits |= (__shfl_sync(mymask, au, (int)i) << i);
                res = bits;
            } else if (o2 == 0x37u) {
                u32 run = 0u;
                for (u32 i = 0; i < 32u; i++) {
                    u32 iv = __shfl_sync(mymask, va, (int)i);
                    u32 il = __shfl_sync(mymask, (u32)alive, (int)i);
                    if (il && i <= lid) run += iv;
                }
                res = run;
            } else {
                u32 cnt = 0u;
                for (u32 i = 0; i < 32u; i++) {
                    u32 ia = __shfl_sync(mymask, au, (int)i);
                    u32 il = __shfl_sync(mymask, (u32)alive, (int)i);
                    if (il && i < lid && ia) cnt++;
                }
                res = cnt;
            }
            if (alive) { if (d2) r[d2] = res; pc++; n++; }
            continue;
        }
        if (!alive) continue;
        if (pc >= code_len) { trap = TRAP_PC; alive = false; continue; }
        u32 w = code[pc];
        u32 op = rop(w);
        n++;
        if (n > step_limit) { trap = TRAP_STEP; break; }
        if ((n & 255u) == 0u && gtimer() > dl) { trap = TRAP_STEP; break; }

        u32 d = rdst(w), a = ra(w), b = rb(w);
        switch (op) {
        case 0x00: r[d] = consts[w & 0x1FFFFFu]; pc++; break;             // MOVC
        case 0x01: r[d] = (u32)rimm(w); pc++; break;                       // MOVI
        case 0x02: r[d] = r[a]; pc++; break;                               // MOV
        case 0x03: r[d] = r[a] + (u32)rimm(w); pc++; break;                // ADDI
        case 0x04: r[d] = r[a] + r[b]; pc++; break;                        // ADD
        case 0x05: r[d] = r[a] - r[b]; pc++; break;                        // SUB
        case 0x06: r[d] = r[a] * r[b]; pc++; break;                        // MUL
        case 0x07: if (r[b] == 0u) { trap = TRAP_DIV0; alive = false; break; }        // DIV
                   r[d] = (u32)((i32)r[a] / (i32)r[b]); pc++; break;
        case 0x08: if (r[b] == 0u) { trap = TRAP_DIV0; alive = false; break; }        // MOD
                   r[d] = (u32)((i32)r[a] % (i32)r[b]); pc++; break;
        case 0x09: r[d] = (u32)(-(i32)r[a]); pc++; break;                  // NEG
        case 0x0A: r[d] = r[a] & r[b]; pc++; break;                        // AND
        case 0x0B: r[d] = r[a] | r[b]; pc++; break;                        // OR
        case 0x0C: r[d] = r[a] ^ r[b]; pc++; break;                        // XOR
        case 0x0D: r[d] = r[a] << (r[b] & 31u); pc++; break;               // SHL
        case 0x0E: r[d] = r[a] >> (r[b] & 31u); pc++; break;               // SHR
        case 0x0F: r[d] = (u32)((i32)r[a] >> (r[b] & 31u)); pc++; break;   // SAR
        case 0x10: r[d] = ~r[a]; pc++; break;                              // NOT
        case 0x11: r[d] = __float_as_uint(__uint_as_float(r[a]) + __uint_as_float(r[b])); pc++; break;
        case 0x12: r[d] = __float_as_uint(__uint_as_float(r[a]) - __uint_as_float(r[b])); pc++; break;
        case 0x13: r[d] = __float_as_uint(__uint_as_float(r[a]) * __uint_as_float(r[b])); pc++; break;
        case 0x14: r[d] = __float_as_uint(__uint_as_float(r[a]) / __uint_as_float(r[b])); pc++; break;
        case 0x15: r[d] = __float_as_uint(sqrtf(__uint_as_float(r[a]))); pc++; break;
        case 0x16: r[d] = r[a] & 0x7FFFFFFFu; pc++; break;                  // FABS
        case 0x17: r[d] = r[a] ^ 0x80000000u; pc++; break;                  // FNEG
    case 0x33: r[d] = __float_as_uint((float)(int)r[a]); pc++; break;            // I2F
    case 0x34: r[d] = (unsigned)(int)__uint_as_float(r[a]); pc++; break;         // F2I
    case 0x35: r[d] = __float_as_uint(expf(__uint_as_float(r[a]))); pc++; break; // EXP
    case 0x2E: { unsigned hf = w & 0x7FFu; float hx = __uint_as_float(r[a]); float hy = __uint_as_float(r[b]);
                 r[d] = __float_as_uint(hf == 0u ? sinf(hx) : (hf == 1u ? cosf(hx) : (hf == 2u ? atan2f(hx, hy) : hx))); pc++; break; } // FUN
        case 0x18: r[d] = __float_as_uint(fminf(__uint_as_float(r[a]), __uint_as_float(r[b]))); pc++; break;
        case 0x19: r[d] = __float_as_uint(fmaxf(__uint_as_float(r[a]), __uint_as_float(r[b]))); pc++; break;
        case 0x1A: aux = (r[a] == r[b]); pc++; break;
        case 0x1B: aux = (r[a] != r[b]); pc++; break;
        case 0x1C: aux = ((i32)r[a] <  (i32)r[b]); pc++; break;
        case 0x1D: aux = ((i32)r[a] <= (i32)r[b]); pc++; break;
        case 0x1E: aux = ((i32)r[a] >  (i32)r[b]); pc++; break;
        case 0x1F: aux = ((i32)r[a] >= (i32)r[b]); pc++; break;
        case 0x20: aux = (__uint_as_float(r[a]) == __uint_as_float(r[b])); pc++; break;
        case 0x21: aux = (__uint_as_float(r[a]) != __uint_as_float(r[b])); pc++; break;
        case 0x22: aux = (__uint_as_float(r[a]) <  __uint_as_float(r[b])); pc++; break;
        case 0x23: aux = (__uint_as_float(r[a]) <= __uint_as_float(r[b])); pc++; break;
        case 0x24: aux = (__uint_as_float(r[a]) >  __uint_as_float(r[b])); pc++; break;
        case 0x25: aux = (__uint_as_float(r[a]) >= __uint_as_float(r[b])); pc++; break;
        case 0x26: pc = aux ? pc + 1 : jump[pc] + 1; break;                 // IF
        case 0x27: pc = jump[pc] + 1; break;                                // ELSE
        case 0x28: pc++; break;                                             // ENDIF
        case 0x29: pc++; break;                                             // LOOP
        case 0x2A: pc = jump[pc] + 1; break;                                // ENDLOOP
        case 0x2B: pc = jump[pc] + 1; break;                                // BREAK
        case 0x2C: pc = jump[pc] + 1; break;                                // CONTINUE
        case 0x2D: ret = r[1]; alive = false; break;                                   // RET
        case 0x2F: case 0x31: {                                             // LOAD / LOADC
            i32 addr = (i32)r[a] + (i32)roff(w) * 4;
            if (addr < 0 || (u32)addr + 4u > arena_len) { trap = TRAP_OOB; alive = false; break; }
            r[d] = *(u32*)(arena + addr);
            pc++; break;
        }
        case 0x30: case 0x32: {                                             // STORE / STOREC
            i32 addr = (i32)r[a] + (i32)roff(w) * 4;
            if (addr < 0 || (u32)addr + 4u > arena_len) { trap = TRAP_OOB; alive = false; break; }
            *(u32*)(arena + addr) = r[d];
            pc++; break;
        }
        case 0x39: r[d] = lane; pc++; break;                                // LANEID
        case 0x3B: r[d] = lanes; pc++; break;                               // LANECOUNT
        case 0x3D: r[d] = (u32)n; pc++; break;                              // CLOCK
        case 0x3E: trap = (u32)rimm(w); alive = false; break;                          // TRAP
        case 0x3F: {                                                        // LOG
            u32 idx = atomicAdd(log_len, 1u);
            if (idx < log_cap) {
                logbuf[idx * 3u + 0u] = r[a];
                logbuf[idx * 3u + 1u] = r[b];
                logbuf[idx * 3u + 2u] = lane;
            }
            pc++; break;
        }
        default:
            trap = TRAP_PC;
            alive = false; break;
        }
    }

    if (lane < lanes) {
        traps[lane] = trap;
        rets[lane] = ret;
        instrs[lane] = n;
    }
}

// ---------------------------------------------------------------------------
// FAST variant: no warp syncs, no lockstep. Picked when the module has no
// cross-lane ops (the common case), where the lockstep loop costs 44% at low
// occupancy. Cross-lane ops are not implemented here by design.
// ---------------------------------------------------------------------------
extern "C" __global__ void hy_vm_run_fast(
    const u32* __restrict__ code, u32 code_len,
    const u32* __restrict__ consts,
    const u32* __restrict__ jump,
    u32 entry_pc,
    u8* arena, u32 arena_len,
    u32 lanes,
    u64 step_limit, u64 deadline_ns,
    u32* __restrict__ traps,
    u32* __restrict__ rets,
    u64* __restrict__ instrs,
    u32* __restrict__ logbuf, u32 log_cap, u32* __restrict__ log_len)
{
    u32 lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;

    u32 r[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) r[i] = 0u;

    bool aux = false;
    u32 pc = entry_pc;
    u64 n = 0;
    u32 trap = NULL_TRAP;
    u32 ret = 0;
    u64 dl = gtimer() + deadline_ns;

    for (;;) {
        if (pc >= code_len) { trap = TRAP_PC; break; }
        u32 w = code[pc];
        u32 op = rop(w);
        n++;
        if (n > step_limit) { trap = TRAP_STEP; break; }
        if ((n & 255u) == 0u && gtimer() > dl) { trap = TRAP_STEP; break; }
        u32 d = rdst(w), a = ra(w), b = rb(w);
        switch (op) {
        case 0x00: r[d] = consts[w & 0x1FFFFFu]; pc++; break;             // MOVC
        case 0x01: r[d] = (u32)rimm(w); pc++; break;                       // MOVI
        case 0x02: r[d] = r[a]; pc++; break;                               // MOV
        case 0x03: r[d] = r[a] + (u32)rimm(w); pc++; break;                // ADDI
        case 0x04: r[d] = r[a] + r[b]; pc++; break;                        // ADD
        case 0x05: r[d] = r[a] - r[b]; pc++; break;                        // SUB
        case 0x06: r[d] = r[a] * r[b]; pc++; break;                        // MUL
        case 0x07: if (r[b] == 0u) { trap = TRAP_DIV0; goto done; }        // DIV
                   r[d] = (u32)((i32)r[a] / (i32)r[b]); pc++; break;
        case 0x08: if (r[b] == 0u) { trap = TRAP_DIV0; goto done; }        // MOD
                   r[d] = (u32)((i32)r[a] % (i32)r[b]); pc++; break;
        case 0x09: r[d] = (u32)(-(i32)r[a]); pc++; break;                  // NEG
        case 0x0A: r[d] = r[a] & r[b]; pc++; break;                        // AND
        case 0x0B: r[d] = r[a] | r[b]; pc++; break;                        // OR
        case 0x0C: r[d] = r[a] ^ r[b]; pc++; break;                        // XOR
        case 0x0D: r[d] = r[a] << (r[b] & 31u); pc++; break;               // SHL
        case 0x0E: r[d] = r[a] >> (r[b] & 31u); pc++; break;               // SHR
        case 0x0F: r[d] = (u32)((i32)r[a] >> (r[b] & 31u)); pc++; break;   // SAR
        case 0x10: r[d] = ~r[a]; pc++; break;                              // NOT
        case 0x11: r[d] = __float_as_uint(__uint_as_float(r[a]) + __uint_as_float(r[b])); pc++; break;
        case 0x12: r[d] = __float_as_uint(__uint_as_float(r[a]) - __uint_as_float(r[b])); pc++; break;
        case 0x13: r[d] = __float_as_uint(__uint_as_float(r[a]) * __uint_as_float(r[b])); pc++; break;
        case 0x14: r[d] = __float_as_uint(__uint_as_float(r[a]) / __uint_as_float(r[b])); pc++; break;
        case 0x15: r[d] = __float_as_uint(sqrtf(__uint_as_float(r[a]))); pc++; break;
        case 0x16: r[d] = r[a] & 0x7FFFFFFFu; pc++; break;                  // FABS
        case 0x17: r[d] = r[a] ^ 0x80000000u; pc++; break;                  // FNEG
    case 0x33: r[d] = __float_as_uint((float)(int)r[a]); pc++; break;            // I2F
    case 0x34: r[d] = (unsigned)(int)__uint_as_float(r[a]); pc++; break;         // F2I
    case 0x35: r[d] = __float_as_uint(expf(__uint_as_float(r[a]))); pc++; break; // EXP
    case 0x2E: { unsigned hf = w & 0x7FFu; float hx = __uint_as_float(r[a]); float hy = __uint_as_float(r[b]);
                 r[d] = __float_as_uint(hf == 0u ? sinf(hx) : (hf == 1u ? cosf(hx) : (hf == 2u ? atan2f(hx, hy) : hx))); pc++; break; } // FUN
        case 0x18: r[d] = __float_as_uint(fminf(__uint_as_float(r[a]), __uint_as_float(r[b]))); pc++; break;
        case 0x19: r[d] = __float_as_uint(fmaxf(__uint_as_float(r[a]), __uint_as_float(r[b]))); pc++; break;
        case 0x1A: aux = (r[a] == r[b]); pc++; break;
        case 0x1B: aux = (r[a] != r[b]); pc++; break;
        case 0x1C: aux = ((i32)r[a] <  (i32)r[b]); pc++; break;
        case 0x1D: aux = ((i32)r[a] <= (i32)r[b]); pc++; break;
        case 0x1E: aux = ((i32)r[a] >  (i32)r[b]); pc++; break;
        case 0x1F: aux = ((i32)r[a] >= (i32)r[b]); pc++; break;
        case 0x20: aux = (__uint_as_float(r[a]) == __uint_as_float(r[b])); pc++; break;
        case 0x21: aux = (__uint_as_float(r[a]) != __uint_as_float(r[b])); pc++; break;
        case 0x22: aux = (__uint_as_float(r[a]) <  __uint_as_float(r[b])); pc++; break;
        case 0x23: aux = (__uint_as_float(r[a]) <= __uint_as_float(r[b])); pc++; break;
        case 0x24: aux = (__uint_as_float(r[a]) >  __uint_as_float(r[b])); pc++; break;
        case 0x25: aux = (__uint_as_float(r[a]) >= __uint_as_float(r[b])); pc++; break;
        case 0x26: pc = aux ? pc + 1 : jump[pc] + 1; break;                 // IF
        case 0x27: pc = jump[pc] + 1; break;                                // ELSE
        case 0x28: pc++; break;                                             // ENDIF
        case 0x29: pc++; break;                                             // LOOP
        case 0x2A: pc = jump[pc] + 1; break;                                // ENDLOOP
        case 0x2B: pc = jump[pc] + 1; break;                                // BREAK
        case 0x2C: pc = jump[pc] + 1; break;                                // CONTINUE
        case 0x2D: ret = r[1]; goto done;                                   // RET
        case 0x2F: case 0x31: {                                             // LOAD / LOADC
            i32 addr = (i32)r[a] + (i32)roff(w) * 4;
            if (addr < 0 || (u32)addr + 4u > arena_len) { trap = TRAP_OOB; goto done; }
            r[d] = *(u32*)(arena + addr);
            pc++; break;
        }
        case 0x30: case 0x32: {                                             // STORE / STOREC
            i32 addr = (i32)r[a] + (i32)roff(w) * 4;
            if (addr < 0 || (u32)addr + 4u > arena_len) { trap = TRAP_OOB; goto done; }
            *(u32*)(arena + addr) = r[d];
            pc++; break;
        }
        case 0x39: r[d] = lane; pc++; break;                                // LANEID
        case 0x3B: r[d] = lanes; pc++; break;                               // LANECOUNT
        case 0x3D: r[d] = (u32)n; pc++; break;                              // CLOCK
        case 0x3E: trap = (u32)rimm(w); goto done;                          // TRAP
        case 0x3F: {                                                        // LOG
            u32 idx = atomicAdd(log_len, 1u);
            if (idx < log_cap) {
                logbuf[idx * 3u + 0u] = r[a];
                logbuf[idx * 3u + 1u] = r[b];
                logbuf[idx * 3u + 2u] = lane;
            }
            pc++; break;
        }
        default:
            trap = TRAP_PC;
            goto done;
        }
    }

done:
    traps[lane] = trap;
    rets[lane] = ret;
    instrs[lane] = n;
}