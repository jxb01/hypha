//! Parser + verifier. The verifier is the security boundary for untrusted bytecode:
//! single pass, linear time, no allocation beyond the jump table.

use crate::ir::{self, effects, op, scope, Fmt, Module};
use crate::Error;

#[derive(Clone)]
pub struct Verified {
    pub module: Module,
    /// Control-flow partners. IF -> ELSE|ENDIF, ELSE -> ENDIF, LOOP -> ENDLOOP,
    /// ENDLOOP|BREAK|CONTINUE -> LOOP. Runtime always resumes at jump[i] + 1.
    pub jump: Vec<u32>,
    /// LOOP-head instruction indices (OSR / epoch anchors).
    pub safepoints: Vec<usize>,
    /// [start, end) code range per function, in function-index order.
    pub extents: Vec<(usize, usize)>,
}

pub fn parse(bytes: &[u8]) -> Result<Module, Error> {
    if bytes.len() < ir::HEADER_SIZE {
        return Err(Error::Truncated);
    }
    if bytes[0..4] != ir::MAGIC {
        return Err(Error::BadMagic);
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != ir::VERSION {
        return Err(Error::BadVersion(version));
    }
    let stored = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    if ir::content_hash(bytes) != stored {
        return Err(Error::BadHash);
    }
    let rd32 = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let entry = rd32(8);
    let n_func = rd32(12) as usize;
    let n_const = rd32(16) as usize;

    let funcs_off = ir::HEADER_SIZE;
    let consts_off = funcs_off + n_func * ir::FUNC_REC;
    let code_off = consts_off + n_const * ir::CONST_REC;
    if bytes.len() < code_off {
        return Err(Error::Truncated);
    }
    let code_bytes = bytes.len() - code_off;
    if code_bytes % 4 != 0 {
        return Err(Error::Truncated);
    }

    let mut funcs = Vec::with_capacity(n_func);
    for i in 0..n_func {
        let o = funcs_off + i * ir::FUNC_REC;
        funcs.push(ir::Func {
            name_hash: rd32(o),
            entry: rd32(o + 4),
            n_regs: bytes[o + 8],
            n_params: bytes[o + 9],
            effects: u16::from_le_bytes([bytes[o + 10], bytes[o + 11]]),
            layout_hash: rd32(o + 12),
        });
    }
    let mut consts = Vec::with_capacity(n_const);
    for i in 0..n_const {
        let o = consts_off + i * ir::CONST_REC;
        consts.push(rd32(o + 4));
    }
    let mut code = Vec::with_capacity(code_bytes / 4);
    for i in 0..code_bytes / 4 {
        let o = code_off + i * 4;
        code.push(rd32(o));
    }
    Ok(Module { entry, funcs, consts, code })
}

pub fn verify(bytes: &[u8], expected_layout: u32) -> Result<Verified, Error> {
    verify_module(parse(bytes)?, expected_layout)
}

pub fn verify_module(module: Module, expected_layout: u32) -> Result<Verified, Error> {
    verify_module_flags(module, expected_layout, 0)
}

/// `flags` opens ISA features that the language cannot emit yet.
pub const FLAG_CROSS_LANE: u32 = 1;

pub fn verify_module_flags(module: Module, expected_layout: u32, flags: u32) -> Result<Verified, Error> {
    let code = &module.code;
    if code.len() > ir::MAX_CODE_WORDS {
        return Err(Error::CodeTooLarge { words: code.len() });
    }
    if module.funcs.is_empty() {
        return Err(Error::Truncated);
    }
    if module.entry as usize >= code.len() {
        return Err(Error::BadFuncEntry { func: 0 });
    }

    // ---- function extents: entries must be strictly increasing -----------------
    let mut order: Vec<usize> = (0..module.funcs.len()).collect();
    order.sort_by_key(|&i| module.funcs[i].entry);
    let mut extents = vec![(0usize, 0usize); module.funcs.len()];
    for (k, &fi) in order.iter().enumerate() {
        let start = module.funcs[fi].entry as usize;
        if start >= code.len() {
            return Err(Error::BadFuncEntry { func: fi });
        }
        if k > 0 && start == module.funcs[order[k - 1]].entry as usize {
            return Err(Error::BadFuncEntry { func: fi });
        }
        let end = if k + 1 < order.len() {
            module.funcs[order[k + 1]].entry as usize
        } else {
            code.len()
        };
        extents[fi] = (start, end);
        let f = &module.funcs[fi];
        if f.n_regs as usize > ir::MAX_REGS || f.n_regs == 0 {
            return Err(Error::BadRegister { at: start, reg: f.n_regs });
        }
        if f.n_params > 31 {
            return Err(Error::BadRegister { at: start, reg: f.n_params });
        }
    }
    if extents[0].0 != 0 {
        return Err(Error::BadFuncEntry { func: 0 });
    }

    // ---- per-instruction operand checks ---------------------------------------
    let mut jump = vec![0u32; code.len()];
    let mut open: Vec<(u8, usize)> = Vec::new(); // 0=IF 1=ELSE 2=LOOP
    struct LoopCtx { start: usize, breaks: Vec<usize>, conts: Vec<usize> }
    let mut loops: Vec<LoopCtx> = Vec::new();
    let mut safepoints: Vec<usize> = Vec::new();

    for i in 0..code.len() {
        let w = code[i];
        let o = ir::op_of(w);
        let fi = (0..module.funcs.len())
            .find(|&k| extents[k].0 <= i && i < extents[k].1)
            .ok_or(Error::BadFuncEntry { func: 0 })?;
        let n_regs = module.funcs[fi].n_regs;
        let chk_reg = |r: u8| -> Result<(), Error> {
            if r as usize >= n_regs as usize { Err(Error::BadRegister { at: i, reg: r }) } else { Ok(()) }
        };
        match ir::fmt(o) {
            Fmt::A => {
                if o > op::LOG { return Err(Error::BadOpcode { at: i, op: o }); }
                chk_reg(ir::dst_of(w))?;
                chk_reg(ir::a_of(w))?;
                chk_reg(ir::b_of(w))?;
            }
            Fmt::B => {
                if !matches!(o, op::MOVI | op::ADDI | op::TRAP) {
                    return Err(Error::BadOpcode { at: i, op: o });
                }
                chk_reg(ir::dst_of(w))?;
                if o != op::TRAP { chk_reg(ir::a_of(w))?; }
            }
            Fmt::C => {
                let t = ir::target_of(w);
                match o {
                    op::CALL => { if t as usize >= module.funcs.len() { return Err(Error::BadOpcode { at: i, op: o }); } }
                    op::IF | op::ELSE | op::ENDIF | op::LOOP | op::ENDLOOP | op::BREAK | op::CONTINUE => {
                        if t as usize >= code.len() { return Err(Error::BadOpcode { at: i, op: o }); }
                    }
                    _ => return Err(Error::BadOpcode { at: i, op: o }),
                }
            }
            Fmt::D => {
                if !matches!(o, op::LOAD | op::STORE | op::LOADC | op::STOREC) {
                    return Err(Error::BadOpcode { at: i, op: o });
                }
                chk_reg(ir::dst_of(w))?;
                chk_reg(ir::a_of(w))?;
                if ir::scope_of(w) > scope::GLOBAL { return Err(Error::BadScope { at: i }); }
            }
            Fmt::E => {
                if o != op::MOVC { return Err(Error::BadOpcode { at: i, op: o }); }
                chk_reg(ir::dst_of(w))?;
                if ir::idx_of(w) as usize >= module.consts.len() { return Err(Error::BadConst { at: i }); }
            }
            Fmt::None => {}
        }

        // effects required by this instruction
        let ef = module.funcs[fi].effects;
        if o == op::LOG && ef & effects::IO == 0 {
            return Err(Error::MissingEffect { at: i, need: effects::IO });
        }
        if matches!(o, op::ATOMADD | op::ATOMCAS | op::ATOMEXCH) && ef & effects::ATOMIC == 0 {
            return Err(Error::MissingEffect { at: i, need: effects::ATOMIC });
        }
        if matches!(o, op::STORE | op::STOREC) && ir::scope_of(w) == scope::GLOBAL && ef & effects::WRITE == 0 {
            return Err(Error::MissingEffect { at: i, need: effects::WRITE });
        }
        if matches!(o, op::COMPACT | op::SCAN | op::BALLOT) {
            if ef & effects::ATOMIC == 0 {
                return Err(Error::MissingEffect { at: i, need: effects::ATOMIC });
            }
            if flags & FLAG_CROSS_LANE == 0 {
                return Err(Error::Unsupported { at: i, what: "cross-lane op (pass FLAG_CROSS_LANE)" });
            }
        }

        // structured control flow bookkeeping
        match o {
            op::IF => open.push((0, i)),
            op::ELSE => match open.pop() {
                Some((0, at)) => { jump[at] = i as u32; open.push((1, i)); }
                _ => return Err(Error::UnbalancedControl { at: i }),
            },
            op::ENDIF => match open.pop() {
                Some((0, at)) | Some((1, at)) => jump[at] = i as u32,
                _ => return Err(Error::UnbalancedControl { at: i }),
            },
            op::LOOP => {
                open.push((2, i));
                safepoints.push(i);
                loops.push(LoopCtx { start: i, breaks: Vec::new(), conts: Vec::new() });
            }
            op::BREAK => match loops.last_mut() {
                Some(l) => l.breaks.push(i),
                None => return Err(Error::UnbalancedControl { at: i }),
            },
            op::CONTINUE => match loops.last_mut() {
                Some(l) => l.conts.push(i),
                None => return Err(Error::UnbalancedControl { at: i }),
            },
            op::ENDLOOP => {
                let l = match open.pop() {
                    Some((2, at)) => at,
                    _ => return Err(Error::UnbalancedControl { at: i }),
                };
                jump[l] = i as u32;
                let ctx = loops.pop().ok_or(Error::UnbalancedControl { at: i })?;
                for b in ctx.breaks { jump[b] = i as u32; }
                for c in ctx.conts { jump[c] = ctx.start as u32; }
                jump[i] = ctx.start as u32;
            }
            _ => {}
        }
    }
    if !open.is_empty() || !loops.is_empty() {
        return Err(Error::UnbalancedControl { at: code.len() });
    }

    // ---- layout hashes --------------------------------------------------------
    if expected_layout != 0 {
        for (k, f) in module.funcs.iter().enumerate() {
            if f.layout_hash != 0 && f.layout_hash != expected_layout {
                return Err(Error::LayoutMismatch { func: k });
            }
        }
    }

    // ---- no recursion ---------------------------------------------------------
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); module.funcs.len()];
    for i in 0..code.len() {
        let w = code[i];
        if ir::op_of(w) == op::CALL {
            let fi = (0..module.funcs.len())
                .find(|&k| extents[k].0 <= i && i < extents[k].1)
                .ok_or(Error::BadFuncEntry { func: 0 })?;
            adj[fi].push(ir::target_of(w) as usize);
        }
    }
    // 0 = white, 1 = grey, 2 = black
    let mut color = vec![0u8; module.funcs.len()];
    for root in 0..module.funcs.len() {
        if color[root] != 0 { continue; }
        color[root] = 1;
        // iterative DFS: (node, child cursor)
        let mut st: Vec<(usize, usize)> = vec![(root, 0)];
        while let Some((n, k)) = st.pop() {
            if k < adj[n].len() {
                st.push((n, k + 1));
                let m = adj[n][k];
                match color[m] {
                    0 => { color[m] = 1; st.push((m, 0)); }
                    1 => return Err(Error::RecursiveCall { from: n, to: m }),
                    _ => {}
                }
            } else {
                color[n] = 2;
            }
        }
    }

    Ok(Verified { module, jump, safepoints, extents })
}