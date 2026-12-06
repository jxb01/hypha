//! AST -> bytecode, v0.2: named types, struct fields in buffers, several kernels.

use std::collections::HashMap;

use hypha_core::ir::{a, b, c, d, e as enc_e, effects, op, scope, Func, Module};

use crate::ast::{BinOp, Expr, FnDecl, Program, Stmt, Ty};

pub struct KernelMeta {
    pub name: String,
    pub entry: u32,
    pub params: Vec<(String, Ty)>,
}

pub struct Compiled {
    pub module: Module,
    pub kernels: Vec<KernelMeta>,
}

impl Compiled {
    pub fn kernel(&self, name: &str) -> Option<usize> {
        self.kernels.iter().position(|k| k.name == name)
    }
}

#[derive(Default)]
struct Types {
    map: HashMap<String, (Vec<(String, Ty, usize)>, usize)>,
}

impl Types {
    fn build(prog: &Program) -> Result<Types, String> {
        let mut t = Types::default();
        for td in &prog.types {
            let mut fields = Vec::new();
            let mut off = 0usize;
            for (n, ty) in &td.fields {
                if matches!(ty, Ty::Buf(_)) {
                    return Err(format!("field {n} cannot be a buffer"));
                }
                fields.push((n.clone(), ty.clone(), off));
                off += 1;
            }
            if t.map.insert(td.name.clone(), (fields, off)).is_some() {
                return Err(format!("duplicate type {}", td.name));
            }
        }
        Ok(t)
    }

    fn elem(&self, elem: &str) -> Result<(usize, Vec<(String, Ty, usize)>), String> {
        if elem == "f32" {
            return Ok((1, vec![]));
        }
        if elem == "i32" {
            return Ok((1, vec![]));
        }
        self.map
            .get(elem)
            .map(|(f, s)| (*s, f.clone()))
            .ok_or_else(|| format!("unknown type {elem}"))
    }
}

struct Cg<'a> {
    code: Vec<u32>,
    consts: Vec<u32>,
    free: Vec<u8>,
    env: HashMap<String, (u8, Ty)>,
    effects: u16,
    types: &'a Types,
    fns: &'a HashMap<String, FnDecl>,
    stack: Vec<String>,
    in_fn: bool,
    struct_vars: HashMap<String, Vec<(String, u8, Ty)>>,
}

impl<'a> Cg<'a> {
    fn alloc(&mut self) -> Result<u8, String> {
        self.free.pop().ok_or_else(|| "out of registers (32 max)".to_string())
    }
    fn free(&mut self, r: u8) {
        if r != 0 {
            self.free.push(r);
        }
    }
    fn f32_const(&mut self, v: f32) -> Result<u8, String> {
        let idx = self.consts.len() as u32;
        self.consts.push(v.to_bits());
        let r = self.alloc()?;
        self.code.push(enc_e(op::MOVC, r, idx));
        Ok(r)
    }
    fn emit(&mut self, ex: &Expr) -> Result<(u8, Ty, bool), String> {
        match ex {
            Expr::Int(v) => {
                let r = self.alloc()?;
                if *v >= -32768 && *v <= 32767 {
                    self.code.push(b(op::MOVI, r, 0, *v as i16));
                } else {
                    let idx = self.consts.len() as u32;
                    self.consts.push(*v as i32 as u32);
                    self.code.push(enc_e(op::MOVC, r, idx));
                }
                Ok((r, Ty::I32, true))
            }
            Expr::Float(v) => Ok((self.f32_const(*v as f32)?, Ty::F32, true)),
            Expr::Ident(n) => {
                let (r, t) = self.env.get(n).cloned().ok_or_else(|| format!("unknown name {n}"))?;
                Ok((r, t, false))
            }
            Expr::Neg(inner) => {
                let (r, t, own) = self.emit(inner)?;
                let dd = self.alloc()?;
                self.code.push(match t {
                    Ty::F32 => a(op::FNEG, dd, r, 0),
                    _ => a(op::NEG, dd, r, 0),
                });
                if own {
                    self.free(r);
                }
                Ok((dd, t, true))
            }
            Expr::Bin(o, l, r) => {
                let (rl, tl, ol) = self.emit(l)?;
                let (rr, tr, orr) = self.emit(r)?;
                if tl != tr {
                    return Err(format!("type mismatch in binary op: {:?} vs {:?}", tl, tr));
                }
                let dd = self.alloc()?;
                let w = match (o, tl.clone()) {
                    (BinOp::Add, Ty::F32) => a(op::FADD, dd, rl, rr),
                    (BinOp::Sub, Ty::F32) => a(op::FSUB, dd, rl, rr),
                    (BinOp::Mul, Ty::F32) => a(op::FMUL, dd, rl, rr),
                    (BinOp::Div, Ty::F32) => a(op::FDIV, dd, rl, rr),
                    (BinOp::Add, _) => a(op::ADD, dd, rl, rr),
                    (BinOp::Sub, _) => a(op::SUB, dd, rl, rr),
                    (BinOp::Mul, _) => a(op::MUL, dd, rl, rr),
                    (BinOp::Div, _) => a(op::DIV, dd, rl, rr),
                    (BinOp::Mod, Ty::I32) => a(op::MOD, dd, rl, rr),
                    (BinOp::Mod, _) => return Err("modulo is integer only".to_string()),
                    _ => return Err("comparison used as a value is not supported".to_string()),
                };
                self.code.push(w);
                if ol { self.free(rl); }
                if orr { self.free(rr); }
                Ok((dd, tl, true))
            }
            Expr::Call(n, args) => match n.as_str() {
                _ if self.fns.contains_key(n) => self.inline_call(n, args),
                "lane_id" => {
                    let dd = self.alloc()?;
                    self.code.push(a(op::LANEID, dd, 0, 0));
                    Ok((dd, Ty::I32, true))
                }
                "lane_count" => {
                    let dd = self.alloc()?;
                    self.code.push(a(op::LANECOUNT, dd, 0, 0));
                    Ok((dd, Ty::I32, true))
                }
                "ballot" | "compact" => {
                    let (o, l, r) = as_cmp(args.first().ok_or("needs a predicate")?)?;
                    self.cmp(&o, l, r)?;
                    self.effects |= effects::ATOMIC;
                    let dd = self.alloc()?;
                    let cop = if n == "ballot" { op::BALLOT } else { op::COMPACT };
                    self.code.push(a(cop, dd, 0, 0));
                    Ok((dd, Ty::I32, true))
                }
                "scan" => {
                    let (r, t, owned) = self.emit(args.first().ok_or("needs a value")?)?;
                    if t != Ty::I32 {
                        return Err("scan is integer only (see docs/CROSSLANE.md)".to_string());
                    }
                    self.effects |= effects::ATOMIC;
                    let dd = self.alloc()?;
                    self.code.push(a(op::SCAN, dd, r, 0));
                    if owned { self.free(r); }
                    Ok((dd, Ty::I32, true))
                }
                other => Err(format!("unknown builtin {other}")),
            },
            Expr::Field(inner, f) => {
                if let Expr::Ident(base) = &**inner {
                    if let Some(fields) = self.struct_vars.get(base) {
                        if let Some((_, r, t)) = fields.iter().find(|(n, _, _)| n == f) {
                            return Ok((*r, t.clone(), false));
                        }
                        return Err(format!("{base} has no field {f}"));
                    }
                }
                Err("field access is only supported on struct variables".to_string())
            }
            Expr::Index { name, idx, field } => {
                let (addr, ty) = self.address(name, idx, field.as_deref())?;
                let dd = self.alloc()?;
                self.code.push(d(op::LOAD, dd, addr, scope::GLOBAL, 0));
                self.free(addr);
                Ok((dd, ty, true))
            }
        }
    }

    fn address(&mut self, name: &str, idx: &Expr, field: Option<&str>) -> Result<(u8, Ty), String> {
        let (base, bt) = self.env.get(name).cloned().ok_or_else(|| format!("unknown buffer {name}"))?;
        let elem = match bt {
            Ty::Buf(e) => e,
            _ => return Err(format!("{name} is not a buffer")),
        };
        let (stride_words, fields) = self.types.elem(&elem)?;
        let (off_words, ty) = match field {
            None => {
                if stride_words != 1 {
                    return Err(format!("{name}[i] needs a field, the element is a struct"));
                }
                let ty = if elem == "f32" { Ty::F32 } else { Ty::I32 };
                (0usize, ty)
            }
            Some(f) => {
                let (_, ft, fo) = fields
                    .iter()
                    .find(|(n, _, _)| n == f)
                    .ok_or_else(|| format!("type {elem} has no field {f}"))?;
                (*fo, ft.clone())
            }
        };

        let (ri, ti, oi) = self.emit(idx)?;
        if ti != Ty::I32 {
            return Err("buffer index must be i32".to_string());
        }
        let rc = self.alloc()?;
        self.code.push(b(op::MOVI, rc, 0, (stride_words * 4) as i16));
        let ro = self.alloc()?;
        self.code.push(a(op::MUL, ro, ri, rc));
        let rb = self.alloc()?;
        self.code.push(a(op::ADD, rb, base, ro));
        if off_words > 0 {
            self.code.push(b(op::ADDI, rb, rb, (off_words * 4) as i16));
        }
        self.free(rc);
        self.free(ro);
        if oi {
            self.free(ri);
        }
        Ok((rb, ty))
    }
    fn cmp(&mut self, o: &BinOp, l: &Expr, r: &Expr) -> Result<(), String> {
        let (rl, tl, ol) = self.emit(l)?;
        let (rr, tr, orr) = self.emit(r)?;
        if tl != tr {
            return Err("comparison type mismatch".to_string());
        }
        let w = match (o, tl) {
            (BinOp::Lt, Ty::F32) => a(op::FLT, 0, rl, rr),
            (BinOp::Le, Ty::F32) => a(op::FLE, 0, rl, rr),
            (BinOp::Gt, Ty::F32) => a(op::FGT, 0, rl, rr),
            (BinOp::Ge, Ty::F32) => a(op::FGE, 0, rl, rr),
            (BinOp::Eq, Ty::F32) => a(op::FEQ, 0, rl, rr),
            (BinOp::Ne, Ty::F32) => a(op::FNE, 0, rl, rr),
            (BinOp::Lt, _) => a(op::ILT, 0, rl, rr),
            (BinOp::Le, _) => a(op::ILE, 0, rl, rr),
            (BinOp::Gt, _) => a(op::IGT, 0, rl, rr),
            (BinOp::Ge, _) => a(op::IGE, 0, rl, rr),
            (BinOp::Eq, _) => a(op::IEQ, 0, rl, rr),
            (BinOp::Ne, _) => a(op::INE, 0, rl, rr),
            _ => return Err("not a comparison".to_string()),
        };
        self.code.push(w);
        if ol { self.free(rl); }
        if orr { self.free(rr); }
        Ok(())
    }
}

pub fn compile(prog: &Program) -> Result<Compiled, String> {
    let types = Types::build(prog)?;
    let mut fns: HashMap<String, FnDecl> = HashMap::new();
    for f in &prog.functions {
        if fns.insert(f.name.clone(), f.clone()).is_some() {
            return Err(format!("duplicate function {}", f.name));
        }
    }
    {
        let mut done: Vec<String> = Vec::new();
        for f in &prog.functions {
            let mut stack = Vec::new();
            if find_cycle(&f.name, &fns, &mut stack, &mut done) {
                return Err(format!("recursion is not supported (in {})", f.name));
            }
        }
    }
    for k in &prog.kernels {
        for (n, t) in &k.params {
            if let Ty::Buf(e) = t {
                types.elem(e).map_err(|_| format!("param {n}: unknown element type {e}"))?;
            }
        }
    }
    let mut shared_consts: Vec<u32> = Vec::new();
    let mut all_code: Vec<u32> = Vec::new();
    let mut funcs: Vec<Func> = Vec::new();
    let mut kernels: Vec<KernelMeta> = Vec::new();

    for k in &prog.kernels {
        let mut g = Cg {
            code: Vec::new(),
            consts: Vec::new(),
            free: (1u8..=31).rev().collect(),
            env: HashMap::new(),
            effects: 0,
            types: &types,
            fns: &fns,
            stack: Vec::new(),
            in_fn: false,
            struct_vars: HashMap::new(),
        };
        for (i, (n, t)) in k.params.iter().enumerate() {
            let r = (i as u8) + 1;
            g.free.retain(|x| *x != r);
            g.env.insert(n.clone(), (r, t.clone()));
        }
        for (i, _) in k.params.iter().enumerate() {
            g.code.push(d(op::LOAD, (i as u8) + 1, 0, scope::LANE, i as i16));
        }
        for st in &k.body {
            gen_stmt(&mut g, st)?;
        }
        g.code.push(c(op::RET, 0));

        let base = shared_consts.len() as u32;
        shared_consts.extend_from_slice(&g.consts);
        let mut code = g.code;
        if base > 0 {
            for w in code.iter_mut() {
                if (*w >> 26) == op::MOVC as u32 {
                    let idx = (*w & 0x1FFFFF) + base;
                    *w = (*w & 0xFFE0_0000) | idx;
                }
            }
        }

        let entry = all_code.len();
        all_code.extend_from_slice(&code);
        funcs.push(Func {
            entry: entry as u32,
            n_regs: 32,
            n_params: k.params.len() as u8,
            effects: g.effects,
            layout_hash: 0,
            name_hash: 0,
        });
        kernels.push(KernelMeta { name: k.name.clone(), entry: entry as u32, params: k.params.clone() });
    }

    Ok(Compiled {
        module: Module { entry: 0, funcs, consts: shared_consts, code: all_code },
        kernels,
    })
}
fn gen_stmt(g: &mut Cg, st: &Stmt) -> Result<(), String> {
    match st {
        Stmt::Var(n, Expr::Ident(src)) if g.struct_vars.contains_key(src) => {
            let regs = g.struct_vars.get(src).unwrap().clone();
            let mut copy = Vec::new();
            for (fname, fr, fty) in regs.iter() {
                let nr = g.alloc()?;
                g.code.push(a(op::MOV, nr, *fr, 0));
                g.env.insert(format!("{n}.{fname}"), (nr, fty.clone()));
                copy.push((fname.clone(), nr, fty.clone()));
            }
            g.struct_vars.insert(n.clone(), copy);
            Ok(())
        }
        Stmt::Var(n, ex) => {
            // var p = src[i];  -> one register per field
            if let Expr::Index { name: buf, idx, field: None } = ex {
                if let Some((base, bt)) = g.env.get(buf).cloned() {
                    if let Ty::Buf(elem) = bt {
                        let (stride, fields) = g.types.elem(&elem)?;
                        if stride > 1 {
                            let mut regs = Vec::new();
                            for (fname, fty, _) in fields.iter() {
                                let (addr, _aft) = g.address(buf, idx, Some(fname))?;
                                let fr = g.alloc()?;
                                g.code.push(d(op::LOAD, fr, addr, scope::GLOBAL, 0));
                                g.free(addr);
                                regs.push((fname.clone(), fr, fty.clone()));
                            }
                            for (fname, fr, fty) in regs.iter() {
                                g.env.insert(format!("{n}.{fname}"), (*fr, fty.clone()));
                            }
                            g.struct_vars.insert(n.clone(), regs);
                            let _ = base;
                            return Ok(());
                        }
                    }
                }
            }
            let (r, t, owned) = g.emit(ex)?;
            if owned {
                g.env.insert(n.clone(), (r, t));
            } else {
                let dd = g.alloc()?;
                g.code.push(a(op::MOV, dd, r, 0));
                g.env.insert(n.clone(), (dd, t));
            }
            Ok(())
        }
        Stmt::Assign(n, Expr::Ident(src))
            if g.struct_vars.contains_key(n) && g.struct_vars.contains_key(src) =>
        {
            let dsts = g.struct_vars.get(n).unwrap().clone();
            let srcs = g.struct_vars.get(src).unwrap().clone();
            for ((fname, dr, _), (sfname, sr, _)) in dsts.iter().zip(srcs.iter()) {
                if fname != sfname {
                    return Err("struct assignment needs matching fields".to_string());
                }
                g.code.push(a(op::MOV, *dr, *sr, 0));
            }
            Ok(())
        }
        Stmt::Assign(n, ex) => {
            let (dst, dt) = g.env.get(n).cloned().ok_or_else(|| format!("unknown name {n}"))?;
            let (r, t, owned) = g.emit(ex)?;
            if t != dt {
                return Err(format!("assign type mismatch to {n}"));
            }
            g.code.push(a(op::MOV, dst, r, 0));
            if owned { g.free(r); }
            Ok(())
        }
        Stmt::Store { name, idx, field: None, val: Expr::Ident(src) } if g.struct_vars.contains_key(src) => {
            let regs = g.struct_vars.get(src).unwrap().clone();
            for (fname, fr, _) in regs.iter() {
                let (addr, _aft) = g.address(name, idx, Some(fname))?;
                g.code.push(d(op::STORE, *fr, addr, scope::GLOBAL, 0));
                g.free(addr);
            }
            g.effects |= effects::WRITE;
            Ok(())
        }
        Stmt::Store { name, idx, field, val } => {
            let (addr, fty) = g.address(name, idx, field.as_deref())?;
            let (r, t, owned) = g.emit(val)?;
            if t != fty {
                return Err("store type mismatch".to_string());
            }
            g.code.push(d(op::STORE, r, addr, scope::GLOBAL, 0));
            g.effects |= effects::WRITE;
            if owned { g.free(r); }
            g.free(addr);
            Ok(())
        }
        Stmt::If(cond, a_, b_) => {
            let (o, l, r) = as_cmp(cond)?;
            g.cmp(&o, l, r)?;
            let if_idx = g.code.len();
            g.code.push(c(op::IF, 0));
            for s in a_ { gen_stmt(g, s)?; }
            let mut else_idx = 0usize;
            if !b_.is_empty() {
                else_idx = g.code.len();
                g.code.push(c(op::ELSE, 0));
                for s in b_ { gen_stmt(g, s)?; }
            }
            let endif_idx = g.code.len();
            g.code.push(c(op::ENDIF, 0));
            g.code[if_idx] = c(op::IF, if else_idx > 0 { else_idx as u32 } else { endif_idx as u32 });
            if else_idx > 0 {
                g.code[else_idx] = c(op::ELSE, endif_idx as u32);
            }
            Ok(())
        }
        Stmt::While(cond, body) => {
            let (o, l, r) = as_cmp(cond)?;
            let loop_idx = g.code.len();
            g.code.push(c(op::LOOP, 0));
            g.cmp(&o, l, r)?;
            let if_idx = g.code.len();
            g.code.push(c(op::IF, 0));
            let brk_at = g.code.len();
            g.code.push(c(op::BREAK, 0));
            g.code.push(c(op::ENDIF, 0));
            for s in body { gen_stmt(g, s)?; }
            let endloop = g.code.len();
            g.code.push(c(op::ENDLOOP, 0));
            g.code[loop_idx] = c(op::LOOP, endloop as u32);
            g.code[if_idx] = c(op::IF, brk_at as u32);
            g.code[brk_at] = c(op::BREAK, endloop as u32);
            Ok(())
        }
        Stmt::SetField(base, field, ex) => {
            let (dst, dt) = g
                .env
                .get(&format!("{base}.{field}"))
                .cloned()
                .ok_or_else(|| format!("{base} has no field {field}"))?;
            let (r, t, owned) = g.emit(ex)?;
            if t != dt {
                return Err(format!("field {base}.{field} type mismatch"));
            }
            g.code.push(a(op::MOV, dst, r, 0));
            if owned { g.free(r); }
            Ok(())
        }
        Stmt::Expr(e) => match e {
            Expr::Call(n, args) if n == "print" => {
                let (r, _, owned) = g.emit(args.first().ok_or("print needs a value")?)?;
                g.code.push(a(op::LOG, 0, 0, r));
                g.effects |= effects::IO;
                if owned { g.free(r); }
                Ok(())
            }
            Expr::Call(n, args) if n == "assert" => {
                let (o, l, r) = as_cmp(args.first().ok_or("assert needs a comparison")?)?;
                // emit the negated comparison, then jump past the trap when the
                // assertion holds
                let neg = match o {
                    BinOp::Lt => BinOp::Ge,
                    BinOp::Le => BinOp::Gt,
                    BinOp::Gt => BinOp::Le,
                    BinOp::Ge => BinOp::Lt,
                    BinOp::Eq => BinOp::Ne,
                    BinOp::Ne => BinOp::Eq,
                    other => other,
                };
                g.cmp(&neg, l, r)?;
                let if_idx = g.code.len();
                g.code.push(c(op::IF, 0));
                g.code.push(c(op::TRAP, 7));
                let endif_idx = g.code.len();
                g.code.push(c(op::ENDIF, 0));
                g.code[if_idx] = c(op::IF, endif_idx as u32);
                Ok(())
            }
            other => {
                let (r, _, owned) = g.emit(other)?;
                if owned { g.free(r); }
                Ok(())
            }
        },
        Stmt::Return(v) => {
            if g.in_fn {
                return Err("early return inside a function is not supported".to_string());
            }
            if v.is_some() {
                return Err("a kernel return takes no value".to_string());
            }
            g.code.push(c(op::RET, 0));
            Ok(())
        }
    }
}

impl<'a> Cg<'a> {
    /// Function calls are inlined: no CALL is emitted, so every backend runs
    /// them unchanged. Recursion and early returns are rejected.
    fn inline_call(&mut self, name: &str, args: &[Expr]) -> Result<(u8, Ty, bool), String> {
        let f = self.fns.get(name).cloned().ok_or_else(|| format!("unknown function {name}"))?;
        if self.stack.iter().any(|s| s == &f.name) {
            return Err(format!("recursion is not supported ({} calls itself)", f.name));
        }
        if args.len() != f.params.len() {
            return Err(format!("{} takes {} arguments, got {}", f.name, f.params.len(), args.len()));
        }

        let mut av = Vec::new();
        for a in args {
            av.push(self.emit(a)?);
        }
        for ((pn, pt), (_, at, _)) in f.params.iter().zip(av.iter()) {
            if pt != at {
                return Err(format!("argument {pn} has type {at:?}, expected {pt:?}"));
            }
        }

        let saved_env = self.env.clone();
        let saved_free = self.free.clone();
        for ((pn, pt), (r, _, _)) in f.params.iter().zip(av.iter()) {
            let pr = self.alloc()?;
            self.code.push(a(op::MOV, pr, *r, 0));
            self.env.insert(pn.clone(), (pr, pt.clone()));
        }
        for (r, _, own) in &av {
            if *own {
                self.free(*r);
            }
        }

        self.stack.push(f.name.clone());
        self.in_fn = true;
        let body = self.gen_fn_body(&f.body);
        self.in_fn = false;
        self.stack.pop();
        let (rr, rt) = body?;

        if f.ret.is_none() {
            return Err(format!("{} returns nothing; call it as a statement", f.name));
        }
        if f.ret.as_ref() != Some(&rt) {
            return Err(format!("{} returns {:?}, body gives {rt:?}", f.name, f.ret));
        }

        let out = self.alloc()?;
        self.code.push(a(op::MOV, out, rr, 0));

        self.env = saved_env;
        self.free = saved_free;
        self.free.retain(|x| *x != out);
        Ok((out, rt, true))
    }

    fn gen_fn_body(&mut self, body: &[Stmt]) -> Result<(u8, Ty), String> {
        if body.is_empty() {
            return Err("empty function body".to_string());
        }
        let (last, rest) = body.split_last().unwrap();
        for s in rest {
            if matches!(s, Stmt::Return(_)) {
                return Err("function bodies must end with a single return".to_string());
            }
            gen_stmt(self, s)?;
        }
        match last {
            Stmt::Return(Some(e)) => {
                let (r, t, _) = self.emit(e)?;
                Ok((r, t))
            }
            _ => Err("function bodies must end with a single return".to_string()),
        }
    }
}


fn collect_calls_expr(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Call(n, args) => {
            out.push(n.clone());
            for a in args {
                collect_calls_expr(a, out);
            }
        }
        Expr::Index { idx, .. } => collect_calls_expr(idx, out),
        Expr::Bin(_, l, r) => {
            collect_calls_expr(l, out);
            collect_calls_expr(r, out);
        }
        Expr::Neg(x) => collect_calls_expr(x, out),
        _ => {}
    }
}

fn collect_calls_stmts(stmts: &[Stmt], out: &mut Vec<String>) {
    for s in stmts {
        match s {
            Stmt::Var(_, e) | Stmt::Assign(_, e) => collect_calls_expr(e, out),
            Stmt::Store { idx, val, .. } => {
                collect_calls_expr(idx, out);
                collect_calls_expr(val, out);
            }
            Stmt::If(c, a, b) => {
                collect_calls_expr(c, out);
                collect_calls_stmts(a, out);
                collect_calls_stmts(b, out);
            }
            Stmt::While(c, b) => {
                collect_calls_expr(c, out);
                collect_calls_stmts(b, out);
            }
            Stmt::Return(Some(e)) => collect_calls_expr(e, out),
            Stmt::Return(None) => {}
            Stmt::Expr(e) => collect_calls_expr(e, out),
            Stmt::SetField(_, _, e) => collect_calls_expr(e, out),
        }
    }
}

fn find_cycle(
    name: &str,
    fns: &HashMap<String, FnDecl>,
    stack: &mut Vec<String>,
    done: &mut Vec<String>,
) -> bool {
    if done.iter().any(|s| s == name) {
        return false;
    }
    if stack.iter().any(|s| s == name) {
        return true;
    }
    stack.push(name.to_string());
    let mut calls = Vec::new();
    if let Some(f) = fns.get(name) {
        collect_calls_stmts(&f.body, &mut calls);
    }
    for c in calls {
        if fns.contains_key(&c) && find_cycle(&c, fns, stack, done) {
            return true;
        }
    }
    stack.pop();
    done.push(name.to_string());
    false
}

fn as_cmp(e: &Expr) -> Result<(BinOp, &Expr, &Expr), String> {
    match e {
        Expr::Bin(o @ (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne), l, r) => {
            Ok((*o, l, r))
        }
        _ => Err("condition must be a comparison".to_string()),
    }
}