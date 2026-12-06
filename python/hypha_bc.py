"""Hypha bytecode encoder, in Python, with no Rust involved.

This is the proof of the "any language can emit bytecode" claim: the format is
a stable contract, so a Python program can generate a module that the Rust
verifier accepts and the GPU backend runs.
"""
import struct

MAGIC = b"HYPH"
VERSION = 1
HEADER = 24
MAX_REGS = 32

# opcodes (must match crates/hypha-core/src/ir.rs)
MOVC, MOVI, MOV, ADDI = 0x00, 0x01, 0x02, 0x03
ADD, SUB, MUL, DIV, MOD, NEG = 0x04, 0x05, 0x06, 0x07, 0x08, 0x09
AND, OR, XOR, SHL, SHR, SAR, NOT = 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10
FADD, FSUB, FMUL, FDIV = 0x11, 0x12, 0x13, 0x14
FSQRT, FABS, FNEG, FMIN, FMAX = 0x15, 0x16, 0x17, 0x18, 0x19
IEQ, INE, ILT, ILE, IGT, IGE = 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F
FEQ, FNE, FLT, FLE, FGT, FGE = 0x20, 0x21, 0x22, 0x23, 0x24, 0x25
IF, ELSE, ENDIF, LOOP, ENDLOOP, BREAK, CONTINUE = 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C
RET, CALL = 0x2D, 0x2E
LOAD, STORE, LOADC, STOREC = 0x2F, 0x30, 0x31, 0x32
I2F, F2I, EXP = 0x33, 0x34, 0x35   # repurposed from the unused atomics
COMPACT, SCAN, BALLOT = 0x36, 0x37, 0x38
LANEID, GROUPID, LANECOUNT, GROUPCOUNT = 0x39, 0x3A, 0x3B, 0x3C
CLOCK, TRAP, LOG = 0x3D, 0x3E, 0x3F

SCOPE_LANE, SCOPE_GROUP, SCOPE_GLOBAL = 0, 1, 2
EF_IO, EF_WRITE, EF_ATOMIC, EF_INPUT = 1, 2, 4, 8


def fmt_a(op, dst, a, b):
    return (op << 26) | ((dst & 31) << 21) | ((a & 31) << 16) | ((b & 31) << 11)


def fmt_b(op, dst, a, imm):
    return (op << 26) | ((dst & 31) << 21) | ((a & 31) << 16) | (imm & 0xFFFF)


def fmt_c(op, target):
    return (op << 26) | (target & 0x03FFFFFF)


def fmt_d(op, dst, base, scope, off):
    return (op << 26) | ((dst & 31) << 21) | ((base & 31) << 16) | ((scope & 15) << 12) | (off & 0xFFF)


def fmt_e(op, dst, idx):
    return (op << 26) | ((dst & 31) << 21) | (idx & 0x1FFFFF)


def _fnv_skip_hash(buf):
    """FNV-1a over the file with the stored hash field (bytes 20..24) skipped."""
    h = 0x811C9DC5
    for i, x in enumerate(buf):
        if 20 <= i < 24:
            continue
        h ^= x
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


class Assembler:
    def __init__(self, n_regs=32, n_params=0, effects=0):
        self.code = []
        self.consts = []
        self.labels = {}
        self.fixups = []  # (index, label, kind)
        self.n_regs = n_regs
        self.n_params = n_params
        self.effects = effects

    # ---- labels -----------------------------------------------------------
    def mark(self, name):
        self.labels[name] = len(self.code)
        return self

    def _emit(self, word):
        self.code.append(word)
        return len(self.code) - 1

    def if_(self, label):
        self._emit(fmt_c(IF, 0))
        self.fixups.append((len(self.code) - 1, label, "if"))
        return self

    def else_(self, label):
        self._emit(fmt_c(ELSE, 0))
        self.fixups.append((len(self.code) - 1, label, "else"))
        return self

    def endif(self):
        self._emit(fmt_c(ENDIF, 0))
        return self

    def loop(self, label):
        self._emit(fmt_c(LOOP, 0))
        self.fixups.append((len(self.code) - 1, label, "loop"))
        return self

    def endloop(self, loop_label):
        self._emit(fmt_c(ENDLOOP, 0))
        self.fixups.append((len(self.code) - 1, loop_label, "endloop"))
        return self

    def brk(self, loop_label):
        self._emit(fmt_c(BREAK, 0))
        self.fixups.append((len(self.code) - 1, loop_label, "break"))
        return self

    def ret(self):
        self._emit(fmt_c(RET, 0))
        return self

    # ---- plain instructions ----------------------------------------------
    def movi(self, d, imm):
        self._emit(fmt_b(MOVI, d, 0, imm)); return self

    def addi(self, d, a, imm):
        self._emit(fmt_b(ADDI, d, a, imm)); return self

    def alu(self, op, d, a, b):
        self._emit(fmt_a(op, d, a, b)); return self

    def load(self, d, base, off, scope=SCOPE_GLOBAL):
        self._emit(fmt_d(LOAD, d, base, scope, off)); return self

    def store(self, src, base, off, scope=SCOPE_GLOBAL):
        self._emit(fmt_d(STORE, src, base, scope, off)); return self

    def lane_id(self, d):
        self._emit(fmt_a(LANEID, d, 0, 0)); return self

    def movc(self, d, value_u32):
        self.consts.append(value_u32)
        self._emit(fmt_e(MOVC, d, len(self.consts) - 1)); return self

    def patch(self):
        for idx, label, kind in self.fixups:
            if label not in self.labels:
                raise KeyError(f"undefined label {label}")
            target = self.labels[label]
            op = self.code[idx] >> 26
            self.code[idx] = fmt_c(op, target)
        self.fixups = []
        return self


def build_module(asm, entry=0, layout_hash=0):
    asm.patch()
    funcs = [(0, entry, asm.n_regs, asm.n_params, asm.effects, layout_hash)]
    buf = bytearray()
    buf += MAGIC
    buf += struct.pack("<HHIII", VERSION, 0, entry, len(funcs), len(asm.consts))
    buf += b"\x00\x00\x00\x00"  # hash placeholder
    for name_hash, ent, nregs, nparams, eff, lh in funcs:
        buf += struct.pack("<IIBBHI", name_hash, ent, nregs, nparams, eff, lh)
    for c in asm.consts:
        buf += struct.pack("<BBBBI", 0, 0, 0, 0, c)
    for w in asm.code:
        buf += struct.pack("<I", w)
    struct.pack_into("<I", buf, 20, _fnv_skip_hash(bytes(buf)))
    return bytes(buf)

# ---------------------------------------------------------------------------
# Multi-kernel module assembly (used by the Python front end)
# ---------------------------------------------------------------------------

def build_multi(kernels, name_hash=0):
    """kernels: [(Assembler, n_params, effects)] -> module bytes with N funcs."""
    code = []
    funcs = []
    consts = []
    for asm, n_params, effects in kernels:
        asm.patch()
        base = len(consts)
        # remap MOVC constants into the shared pool
        words = []
        for w in asm.code:
            if (w >> 26) == MOVC:
                idx = (w & 0x1FFFFF) + base
                w = (w & 0xFFE0_0000) | idx
            words.append(w)
        funcs.append((0, len(code), asm.n_regs, n_params, effects, 0))
        code.extend(words)
        consts.extend(asm.consts)

    buf = bytearray()
    buf += MAGIC
    buf += struct.pack("<HHIII", VERSION, 0, 0, len(funcs), len(consts))
    buf += b"\x00\x00\x00\x00"
    for name_hash_, ent, nregs, nparams, eff, lh in funcs:
        buf += struct.pack("<IIBBHI", name_hash_, ent, nregs, nparams, eff, lh)
    for c in consts:
        buf += struct.pack("<BBBBI", 0, 0, 0, 0, c)
    for w in code:
        buf += struct.pack("<I", w)
    struct.pack_into("<I", buf, 20, _fnv_skip_hash(bytes(buf)))
    return bytes(buf)