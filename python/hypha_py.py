"""Hypha front end for a restricted subset of Python syntax.

This is the second front end for the runtime (the first is crates/language).
It proves the separation: the runtime consumes bytecode and knows nothing about
any source language, so a Python compiler can target it without touching Rust.

What the subset looks like:

    class Particle(Struct):
        px: f32
        py: f32
        vx: f32
        vy: f32

    @kernel
    def step(p: buf(Particle), n: i32, dt: f32, g: f32):
        i = lane_id()
        if i >= n:
            return
        q = p[i]
        q.vy = q.vy + g * dt
        p[i] = q

Supported: typed params, struct fields in buffers, local struct values,
if/while/return, arithmetic and comparisons, assert, print, lane_id,
and the cross-lane ballot/compact/scan.

Not supported yet: calling another function, for loops, lists, strings.
"""

import ast
import struct

import hypha_bc as hb

# Markers so a kernel file can be imported and executed as normal Python.
# The compiler only reads the AST; these objects are never used at runtime.
class Struct:
    pass


def kernel(fn):
    return fn


def buf(_t):
    return None


f32 = "f32"
i32 = "i32"

SCOPE_LANE = hb.SCOPE_LANE
SCOPE_GLOBAL = hb.SCOPE_GLOBAL


class CompileError(Exception):
    pass


def _name_of(node):
    """Name or Attribute -> its last component, so hypha_py.kernel == kernel."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _type_from_annotation(node, structs):
    """f32 / i32 / buf(T) -> a type descriptor."""
    nm = _name_of(node)
    if nm is not None and not isinstance(node, ast.Call):
        if nm in ("f32", "float"):
            return ("f32",)
        if nm in ("i32", "int"):
            return ("i32",)
        raise CompileError(f"unknown type {nm}")
    if isinstance(node, ast.Call) and _name_of(node.func) == "buf":
        arg = node.args[0]
        elem = _name_of(arg)
        if elem is not None:
            if elem not in structs and elem not in ("f32", "i32"):
                raise CompileError(f"unknown element type {elem}")
            return ("buf", elem)
        raise CompileError("buf() needs a type name")
    raise CompileError("unsupported annotation")


class Kernel:
    def __init__(self, name, params, structs):
        self.name = name
        self.params = params          # [(name, type)]
        self.structs = structs        # name -> [(field, type)]
        self.asm = hb.Assembler(n_regs=32, n_params=len(params), effects=0)
        self.free = list(range(31, 0, -1))
        self.env = {}                 # name -> (kind, payload, type)

        # parameters live in r1..rN, loaded from the head of the arena
        for idx, (pname, pty) in enumerate(params):
            reg = idx + 1
            self.free.remove(reg)
            self.env[pname] = ("scalar", reg, pty)
            self.asm.load(reg, 0, idx, SCOPE_LANE)

    # ---- registers -------------------------------------------------------
    def alloc(self):
        if not self.free:
            raise CompileError("out of registers")
        return self.free.pop()

    def release(self, reg):
        if reg != 0:
            self.free.append(reg)

    def emit(self, word):
        self.asm._emit(word)
        return len(self.asm.code) - 1

    def f32_const(self, value):
        reg = self.alloc()
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        self.asm.movc(reg, bits)
        return reg

    # ---- types -----------------------------------------------------------
    def elem_layout(self, elem):
        if elem in ("f32", "i32"):
            return 1, []
        fields = self.structs.get(elem)
        if fields is None:
            raise CompileError(f"unknown struct {elem}")
        return len(fields), fields

    def field_offset(self, elem, field):
        _, fields = self.elem_layout(elem)
        for idx, (fname, fty) in enumerate(fields):
            if fname == field:
                return idx, fty
        raise CompileError(f"{elem} has no field {field}")

    # ---- addresses -------------------------------------------------------
    def address(self, buf_name, index_expr, field):
        entry = self.env.get(buf_name)
        if entry is None or entry[0] != "scalar" or entry[2][0] != "buf":
            raise CompileError(f"{buf_name} is not a buffer")
        base = entry[1]
        elem = entry[2][1]
        stride, fields = self.elem_layout(elem)
        if field is None:
            if stride != 1:
                raise CompileError(f"{buf_name}[i] is a struct; name a field")
            off_words = 0
            fty = (elem,)
        else:
            off_words, fty = self.field_offset(elem, field)

        ireg, ity, iown = self.expr(index_expr)
        if ity != ("i32",):
            raise CompileError("buffer index must be i32")
        stride_reg = self.alloc()
        self.emit(hb.fmt_b(hb.MOVI, stride_reg, 0, stride * 4))
        off_reg = self.alloc()
        self.emit(hb.fmt_a(hb.MUL, off_reg, ireg, stride_reg))
        addr = self.alloc()
        self.emit(hb.fmt_a(hb.ADD, addr, base, off_reg))
        if off_words:
            self.emit(hb.fmt_b(hb.ADDI, addr, addr, off_words * 4))
        self.release(stride_reg)
        self.release(off_reg)
        if iown:
            self.release(ireg)
        return addr, fty

    # ---- expressions -----------------------------------------------------
    def expr(self, node):
        """Returns (reg, type, owned)."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise CompileError("bool literals are not supported")
            if isinstance(node.value, int):
                reg = self.alloc()
                if -32768 <= node.value <= 32767:
                    self.emit(hb.fmt_b(hb.MOVI, reg, 0, node.value))
                else:
                    idx = len(self.asm.consts)
                    self.asm.consts.append(node.value & 0xFFFFFFFF)
                    self.emit(hb.fmt_e(hb.MOVC, reg, idx))
                return reg, ("i32",), True
            if isinstance(node.value, float):
                return self.f32_const(node.value), ("f32",), True
            raise CompileError(f"unsupported literal {node.value!r}")

        if isinstance(node, ast.Name):
            entry = self.env.get(node.id)
            if entry is None:
                raise CompileError(f"unknown name {node.id}")
            if entry[0] != "scalar":
                raise CompileError(f"{node.id} is a struct value; read a field")
            return entry[1], entry[2], False

        if isinstance(node, ast.Attribute):
            # buf[i].field  -> direct field access on a struct buffer
            if isinstance(node.value, ast.Subscript) and isinstance(node.value.value, ast.Name):
                addr, fty = self.address(node.value.value.id, node.value.slice, node.attr)
                dst = self.alloc()
                self.emit(hb.fmt_d(hb.LOAD, dst, addr, SCOPE_GLOBAL, 0))
                self.release(addr)
                return dst, fty, True
            # q.field  where q is a struct value
            inner = node.value
            if isinstance(inner, ast.Name):
                entry = self.env.get(inner.id)
                if entry and entry[0] == "struct":
                    regs = entry[1]
                    if node.attr not in regs:
                        raise CompileError(f"{inner.id} has no field {node.attr}")
                    reg, fty = regs[node.attr]
                    return reg, fty, False
            raise CompileError("field access needs a struct value")

        if isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name):
                raise CompileError("only buf[i] indexing is supported")
            field = node.slice.attr if isinstance(node.slice, ast.Attribute) else None
            idx = node.slice.value if isinstance(node.slice, ast.Attribute) else node.slice
            addr, fty = self.address(node.value.id, idx, field)
            dst = self.alloc()
            self.emit(hb.fmt_d(hb.LOAD, dst, addr, SCOPE_GLOBAL, 0))
            self.release(addr)
            return dst, fty, True

        if isinstance(node, ast.BinOp):
            left, lt, lown = self.expr(node.left)
            right, rt, rown = self.expr(node.right)
            if lt != rt:
                raise CompileError(f"type mismatch: {lt} vs {rt}")
            dst = self.alloc()
            op = {
                ast.Add: hb.FADD if lt == ("f32",) else hb.ADD,
                ast.Sub: hb.FSUB if lt == ("f32",) else hb.SUB,
                ast.Mult: hb.FMUL if lt == ("f32",) else hb.MUL,
                ast.Div: hb.FDIV if lt == ("f32",) else hb.DIV,
                ast.Mod: None if lt == ("f32",) else hb.MOD,
                ast.FloorDiv: None if lt == ("f32",) else hb.DIV,
                ast.BitAnd: None if lt == ("f32",) else hb.AND,
                ast.BitOr: None if lt == ("f32",) else hb.OR,
                ast.BitXor: None if lt == ("f32",) else hb.XOR,
                ast.LShift: None if lt == ("f32",) else hb.SHL,
                ast.RShift: None if lt == ("f32",) else hb.SHR,
            }.get(type(node.op))
            if op is None:
                raise CompileError(f"unsupported operator {type(node.op).__name__} for {lt}")
            self.emit(hb.fmt_a(op, dst, left, right))
            if lown:
                self.release(left)
            if rown:
                self.release(right)
            return dst, lt, True

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            reg, ty, owned = self.expr(node.operand)
            dst = self.alloc()
            self.emit(hb.fmt_a(hb.FNEG if ty == ("f32",) else hb.NEG, dst, reg, 0))
            if owned:
                self.release(reg)
            return dst, ty, True

        if isinstance(node, ast.Call):
            fname = node.func.id if isinstance(node.func, ast.Name) else None
            if fname in ("f32", "i32"):
                arg, ty, owned = self.expr(node.args[0])
                dst = self.alloc()
                if fname == "f32":
                    if ty != ("i32",):
                        raise CompileError("f32() takes an i32")
                    self.emit(hb.fmt_a(hb.I2F, dst, arg, 0))
                    out_ty = ("f32",)
                else:
                    if ty != ("f32",):
                        raise CompileError("i32() takes an f32")
                    self.emit(hb.fmt_a(hb.F2I, dst, arg, 0))
                    out_ty = ("i32",)
                if owned:
                    self.release(arg)
                return dst, out_ty, True
            if fname in ("sin", "cos"):
                arg, ty, owned = self.expr(node.args[0])
                if ty != ("f32",):
                    raise CompileError("%s takes an f32" % fname)
                dst = self.alloc()
                self.emit(hb.fmt_a(hb.FUN, dst, arg, 0) | (0 if fname == "sin" else 1))
                if owned:
                    self.release(arg)
                return dst, ("f32",), True
            if fname == "atan2":
                y, yty, yown = self.expr(node.args[0])
                x, xty, xown = self.expr(node.args[1])
                if yty != ("f32",) or xty != ("f32",):
                    raise CompileError("atan2 takes f32 operands")
                dst = self.alloc()
                self.emit(hb.fmt_a(hb.FUN, dst, y, x) | 2)
                if yown:
                    self.release(y)
                if xown:
                    self.release(x)
                return dst, ("f32",), True
            if fname == "exp":
                arg, ty, owned = self.expr(node.args[0])
                if ty != ("f32",):
                    raise CompileError("exp takes an f32")
                dst = self.alloc()
                self.emit(hb.fmt_a(hb.EXP, dst, arg, 0))
                if owned:
                    self.release(arg)
                return dst, ("f32",), True
            if fname in ("sqrt", "abs", "min", "max"):
                if len(node.args) == 1:
                    arg, ty, owned = self.expr(node.args[0])
                    if ty != ("f32",):
                        raise CompileError("%s takes an f32" % fname)
                    dst = self.alloc()
                    self.emit(hb.fmt_a({"sqrt": hb.FSQRT, "abs": hb.FABS}.get(fname, hb.FSQRT), dst, arg, 0))
                    if owned:
                        self.release(arg)
                    return dst, ("f32",), True
                if len(node.args) == 2:
                    lft, lt, lown = self.expr(node.args[0])
                    rgt, rt, rown = self.expr(node.args[1])
                    if lt != ("f32",) or rt != ("f32",):
                        raise CompileError("%s takes f32 operands" % fname)
                    dst = self.alloc()
                    self.emit(hb.fmt_a(hb.FMIN if fname == "min" else hb.FMAX, dst, lft, rgt))
                    if lown:
                        self.release(lft)
                    if rown:
                        self.release(rgt)
                    return dst, ("f32",), True
            if fname == "lane_id":
                dst = self.alloc()
                self.emit(hb.fmt_a(hb.LANEID, dst, 0, 0))
                return dst, ("i32",), True
            if fname in ("ballot", "compact", "scan"):
                self.asm.effects |= hb.EF_ATOMIC
                dst = self.alloc()
                if fname == "scan":
                    arg, ty, owned = self.expr(node.args[0])
                    if ty != ("i32",):
                        raise CompileError("scan takes an integer")
                    self.emit(hb.fmt_a(hb.SCAN, dst, arg, 0))
                    if owned:
                        self.release(arg)
                else:
                    self.cmp(node.args[0])
                    self.emit(hb.fmt_a(hb.BALLOT if fname == "ballot" else hb.COMPACT, dst, 0, 0))
                return dst, ("i32",), True
            raise CompileError(f"unsupported call {fname}")

        raise CompileError(f"unsupported expression {type(node).__name__}")

    def cmp(self, node):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            raise CompileError("condition must be a single comparison")
        left, lt, lown = self.expr(node.left)
        right, rt, rown = self.expr(node.comparators[0])
        if lt != rt:
            raise CompileError("comparison type mismatch")
        table = {
            ast.Lt: hb.FLT if lt == ("f32",) else hb.ILT,
            ast.LtE: hb.FLE if lt == ("f32",) else hb.ILE,
            ast.Gt: hb.FGT if lt == ("f32",) else hb.IGT,
            ast.GtE: hb.FGE if lt == ("f32",) else hb.IGE,
            ast.Eq: hb.FEQ if lt == ("f32",) else hb.IEQ,
            ast.NotEq: hb.FNE if lt == ("f32",) else hb.INE,
        }
        op = table.get(type(node.ops[0]))
        if op is None:
            raise CompileError("unsupported comparison")
        self.emit(hb.fmt_a(op, 0, left, right))
        if lown:
            self.release(left)
        if rown:
            self.release(right)

    # ---- statements ------------------------------------------------------
    def _negated(self, node):
        """while needs the exit condition: IF jumps when the comparison is FALSE."""
        if not isinstance(node, ast.Compare):
            raise CompileError("while needs a comparison")
        flip = {
            ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE,
            ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
        }
        return ast.Compare(
            left=node.left,
            ops=[flip[type(node.ops[0])]()],
            comparators=node.comparators,
        )

    def _label(self, kind):
        self.asm._label_seq = getattr(self.asm, "_label_seq", 0) + 1
        return "%s%d" % (kind, self.asm._label_seq)

    def block(self, stmts):
        for s in stmts:
            self.stmt(s)

    def stmt(self, node):
        if isinstance(node, ast.Return):
            self.emit(hb.fmt_c(hb.RET, 0))
            return

        if isinstance(node, ast.Assign):
            self.assign(node.targets[0], node.value)
            return

        if isinstance(node, ast.AugAssign):
            lhs = node.target
            value = ast.BinOp(left=ast.parse(ast.unparse(lhs)).body[0].value, op=node.op, right=node.value)
            self.assign(lhs, value)
            return

        if isinstance(node, ast.If):
            self.cmp(node.test)
            if node.orelse:
                else_l = self._label("else")
                end_l = self._label("end")
                self.asm.if_(else_l)
                self.block(node.body)
                self.asm.mark(else_l)
                self.asm.else_(end_l)
                self.block(node.orelse)
                self.asm.mark(end_l)
                self.asm.endif()
            else:
                end_l = self._label("end")
                self.asm.if_(end_l)
                self.block(node.body)
                self.asm.mark(end_l)
                self.asm.endif()
            return

        if isinstance(node, ast.While):
            top = self._label("loop")
            brk_l = self._label("brk")
            self.asm.loop(top)
            self.cmp(self._negated(node.test))
            self.asm.if_(brk_l)
            self.asm.mark(brk_l)
            self.asm.brk(top)
            self.asm.endif()
            self.block(node.body)
            self.asm.mark(top)
            self.asm.endloop(top)
            return

        if isinstance(node, ast.Assert):
            if not isinstance(node.test, ast.Compare):
                raise CompileError("assert needs a comparison")
            negate = {
                ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE,
                ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
            }
            test = node.test
            flipped = ast.Compare(
                left=test.left,
                ops=[negate[type(test.ops[0])]()],
                comparators=test.comparators,
            )
            self.cmp(flipped)
            end_l = self._label("end")
            self.asm.if_(end_l)
            self.emit(hb.fmt_c(hb.TRAP, 7))
            self.asm.mark(end_l)
            self.asm.endif()
            return

        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            fname = call.func.id if isinstance(call.func, ast.Name) else None
            if fname == "print":
                reg, _, owned = self.expr(call.args[0])
                self.asm.effects |= hb.EF_IO
                self.emit(hb.fmt_a(hb.LOG, 0, 0, reg))
                if owned:
                    self.release(reg)
                return
            if fname == "assert":
                negate = {
                    ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE,
                    ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
                }
                test = call.args[0]
                if not isinstance(test, ast.Compare):
                    raise CompileError("assert needs a comparison")
                flipped = ast.Compare(left=test.left, ops=[negate[type(test.ops[0])]()], comparators=test.comparators)
                self.cmp(flipped)
                self.asm.if_(self._label("end"))
                self.emit(hb.fmt_c(hb.TRAP, 7))
                endif = self.emit(hb.fmt_c(hb.ENDIF, 0))
                self.asm.code[if_idx] = hb.fmt_c(hb.IF, endif)
                return
            raise CompileError(f"unsupported statement call {fname}")

        raise CompileError(f"unsupported statement {type(node).__name__}")

    def assign(self, target, value):
        if isinstance(target, ast.Name):
            entry = self.env.get(target.id)
            if entry and entry[0] == "struct":
                # whole-struct copy from a buffer element or another struct
                self.copy_struct(target.id, value)
                return
            if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name):
                elem_entry = self.env.get(value.value.id)
                if elem_entry and elem_entry[2][0] == "buf":
                    _, elem = elem_entry[2]
                    stride, fields = self.elem_layout(elem)
                    if stride > 1:
                        self.bind_struct(target.id, value, elem, fields)
                        return
            reg, ty, owned = self.expr(value)
            if entry is None:
                self.env[target.id] = ("scalar", reg, ty)
                return
            if entry[2] != ty:
                raise CompileError(f"assignment type mismatch to {target.id}")
            self.emit(hb.fmt_a(hb.MOV, entry[1], reg, 0))
            if owned:
                self.release(reg)
            return

        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Subscript):
            inner = target.value
            if not isinstance(inner.value, ast.Name):
                raise CompileError("unsupported field store target")
            addr, fty = self.address(inner.value.id, inner.slice, target.attr)
            reg, ty, owned = self.expr(value)
            if ty != fty:
                raise CompileError("field store type mismatch")
            self.emit(hb.fmt_d(hb.STORE, reg, addr, SCOPE_GLOBAL, 0))
            self.asm.effects |= hb.EF_WRITE
            if owned:
                self.release(reg)
            self.release(addr)
            return

        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            entry = self.env.get(target.value.id)
            if entry and entry[0] == "struct":
                regs = entry[1]
                if target.attr not in regs:
                    raise CompileError(f"no field {target.attr}")
                dst, dst_ty = regs[target.attr]
                reg, ty, owned = self.expr(value)
                if ty != dst_ty:
                    raise CompileError("field type mismatch")
                self.emit(hb.fmt_a(hb.MOV, dst, reg, 0))
                if owned:
                    self.release(reg)
                return

        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            buf = target.value.id
            field = target.slice.attr if isinstance(target.slice, ast.Attribute) else None
            idx = target.slice.value if isinstance(target.slice, ast.Attribute) else target.slice
            entry = self.env.get(buf)
            if entry is None or entry[2][0] != "buf":
                raise CompileError(f"{buf} is not a buffer")
            _, elem = entry[2]
            if field is None and elem not in ("f32", "i32"):
                # storing a whole struct value
                if isinstance(value, ast.Name) and self.env.get(value.id, [None])[0] == "struct":
                    self.store_struct(buf, idx, value.id)
                    return
                raise CompileError("store a field or a struct value")
            addr, fty = self.address(buf, idx, field)
            reg, ty, owned = self.expr(value)
            if ty != fty:
                raise CompileError("store type mismatch")
            self.emit(hb.fmt_d(hb.STORE, reg, addr, SCOPE_GLOBAL, 0))
            self.asm.effects |= hb.EF_WRITE
            if owned:
                self.release(reg)
            self.release(addr)
            return

        raise CompileError("unsupported assignment target")

    def bind_struct(self, name, subscript, elem, fields):
        regs = {}
        for fname, fty in fields:
            addr, _ = self.address(subscript.value.id, subscript.slice, fname)
            reg = self.alloc()
            self.emit(hb.fmt_d(hb.LOAD, reg, addr, SCOPE_GLOBAL, 0))
            self.release(addr)
            regs[fname] = (reg, fty)
        self.env[name] = ("struct", regs, ("struct", elem))

    def copy_struct(self, name, value):
        dst = self.env[name][1]
        if isinstance(value, ast.Name):
            src = self.env.get(value.id)
            if not src or src[0] != "struct":
                raise CompileError(f"{value.id} is not a struct value")
            for fname, (dreg, fty) in dst.items():
                sreg = src[1][fname][0]
                self.emit(hb.fmt_a(hb.MOV, dreg, sreg, 0))
            return
        raise CompileError("struct assignment from this expression is not supported")

    def store_struct(self, buf, idx, src_name):
        regs = self.env[src_name][1]
        for fname, (reg, _) in regs.items():
            addr, _ = self.address(buf, idx, fname)
            self.emit(hb.fmt_d(hb.STORE, reg, addr, SCOPE_GLOBAL, 0))
            self.release(addr)
        self.asm.effects |= hb.EF_WRITE


def compile_source(src, kernel_names=None):
    """Compile a Python source subset to Hypha bytecode. Returns (blob, names)."""
    tree = ast.parse(src)

    structs = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(_name_of(b) == "Struct" for b in node.bases):
            fields = []
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    fields.append((item.target.id, _type_from_annotation(item.annotation, structs)))
            structs[node.name] = fields

    kernels = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        is_kernel = any(_name_of(d) == "kernel" for d in node.decorator_list)
        if not is_kernel:
            continue
        if kernel_names and node.name not in kernel_names:
            continue
        params = []
        for arg in node.args.args:
            if arg.annotation is None:
                raise CompileError(f"parameter {arg.arg} needs a type annotation")
            params.append((arg.arg, _type_from_annotation(arg.annotation, structs)))
        k = Kernel(node.name, params, structs)
        k.block(node.body)
        k.emit(hb.fmt_c(hb.RET, 0))
        kernels.append((k.asm, len(params), k.asm.effects, node.name))

    if not kernels:
        raise CompileError("no @kernel functions found")

    blob = hb.build_multi([(a, n, e) for a, n, e, _ in kernels])
    return blob, [n for _, _, _, n in kernels]


def compile_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return compile_source(f.read())