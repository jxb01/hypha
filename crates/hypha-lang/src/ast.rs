//! v0.2 front end: named types, struct fields in buffers, multiple kernels.
//!
//!   type Particle = { pos: f32, vel: f32 }
//!   kernel step(p: buf<Particle>, n: i32, dt: f32) { ... p[i].pos ... }

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    I32,
    F32,
    /// buffer whose element type is the named type ("f32" / "i32" / a struct)
    Buf(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64),
    Float(f64),
    Ident(String),
    Index { name: String, idx: Box<Expr>, field: Option<String> },
    Field(Box<Expr>, String),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Var(String, Expr),
    Assign(String, Expr),
    Store { name: String, idx: Expr, field: Option<String>, val: Expr },
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    Return(Option<Expr>),
    Expr(Expr),
    SetField(String, String, Expr),
}

#[derive(Clone, Debug)]
pub struct TypeDecl {
    pub name: String,
    pub fields: Vec<(String, Ty)>,
}

#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub ret: Option<Ty>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub types: Vec<TypeDecl>,
    pub functions: Vec<FnDecl>,
    pub kernels: Vec<Kernel>,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    Punct(char),
    Op(String),
    Kw(String),
    Eof,
}

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() { i += 1; continue; }
        if c == '/' && i + 1 < b.len() && b[i + 1] == '/' {
            while i < b.len() && b[i] != '\n' { i += 1; }
            continue;
        }
        if c.is_ascii_digit() {
            let st = i;
            while i < b.len() && b[i].is_ascii_digit() { i += 1; }
            if i < b.len() && b[i] == '.' {
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() { i += 1; }
                let s: String = b[st..i].iter().collect();
                out.push(Tok::Float(s.parse().map_err(|_| "bad float")?));
            } else {
                let s: String = b[st..i].iter().collect();
                out.push(Tok::Int(s.parse().map_err(|_| "bad int")?));
            }
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') { i += 1; }
            let s: String = b[st..i].iter().collect();
            match s.as_str() {
                "type" | "kernel" | "fn" | "var" | "if" | "else" | "while" | "return" | "buf" => out.push(Tok::Kw(s)),
                _ => out.push(Tok::Ident(s)),
            }
            continue;
        }
        let two: String = b[i..(i + 2).min(b.len())].iter().collect();
        if ["<=", ">=", "==", "!=", "->"].contains(&two.as_str()) {
            out.push(Tok::Op(two));
            i += 2;
            continue;
        }
        if "=+-*/%<>".contains(c) { out.push(Tok::Op(c.to_string())); i += 1; continue; }
        if "(){},:;[].".contains(c) { out.push(Tok::Punct(c)); i += 1; continue; }
        return Err(format!("unexpected character {c:?}"));
    }
    out.push(Tok::Eof);
    Ok(out)
}

struct P { t: Vec<Tok>, i: usize }

impl P {
    fn peek(&self) -> &Tok { &self.t[self.i] }
    fn eat(&mut self, tok: &Tok) -> Result<(), String> {
        if self.peek() == tok { self.i += 1; Ok(()) } else { Err(format!("expected {:?}, found {:?}", tok, self.peek())) }
    }
    fn punct(&mut self, c: char) -> Result<(), String> { self.eat(&Tok::Punct(c)) }
    fn kw(&mut self, k: &str) -> Result<(), String> { self.eat(&Tok::Kw(k.to_string())) }
    fn ident(&mut self) -> Result<String, String> {
        match self.peek().clone() {
            Tok::Ident(s) => { self.i += 1; Ok(s) }
            other => Err(format!("expected identifier, found {:?}", other)),
        }
    }

    fn ty(&mut self) -> Result<Ty, String> {
        match self.peek().clone() {
            Tok::Ident(n) => {
                self.i += 1;
                match n.as_str() {
                    "i32" => Ok(Ty::I32),
                    "f32" => Ok(Ty::F32),
                    other => Ok(Ty::Buf(other.to_string())),   // named struct element
                }
            }
            Tok::Kw(k) if k == "buf" => {
                self.i += 1;
                self.eat(&Tok::Op("<".into()))?;
                let inner = self.ident()?;
                self.eat(&Tok::Op(">".into()))?;
                Ok(Ty::Buf(inner))
            }
            other => Err(format!("expected type, found {:?}", other)),
        }
    }

    fn program(&mut self) -> Result<Program, String> {
        let mut prog = Program::default();
        loop {
            match self.peek().clone() {
                Tok::Kw(k) if k == "type" => {
                    self.i += 1;
                    let name = self.ident()?;
                    self.eat(&Tok::Op("=".into()))?;
                    self.punct('{')?;
                    let mut fields = Vec::new();
                    while self.peek() != &Tok::Punct('}') {
                        let f = self.ident()?;
                        self.punct(':')?;
                        let t = self.ty()?;
                        fields.push((f, t));
                        if self.peek() == &Tok::Punct(',') { self.i += 1; }
                    }
                    self.punct('}')?;
                    prog.types.push(TypeDecl { name, fields });
                }
                Tok::Kw(k) if k == "kernel" => prog.kernels.push(self.kernel()?),
                Tok::Kw(k) if k == "fn" => prog.functions.push(self.function()?),
                Tok::Eof => break,
                other => return Err(format!("unexpected token: {:?}", other)),
            }
        }
        Ok(prog)
    }

    fn function(&mut self) -> Result<FnDecl, String> {
        self.kw("fn")?;
        let name = self.ident()?;
        self.punct('(')?;
        let mut params = Vec::new();
        if self.peek() != &Tok::Punct(')') {
            loop {
                let pn = self.ident()?;
                self.punct(':')?;
                let t = self.ty()?;
                params.push((pn, t));
                if self.peek() == &Tok::Punct(',') { self.i += 1; } else { break; }
            }
        }
        self.punct(')')?;
        let ret = if self.peek() == &Tok::Op("->".into()) {
            self.i += 1;
            Some(self.ty()?)
        } else {
            None
        };
        let body = self.block()?;
        Ok(FnDecl { name, params, ret, body })
    }

    fn kernel(&mut self) -> Result<Kernel, String> {
        self.kw("kernel")?;
        let name = self.ident()?;
        self.punct('(')?;
        let mut params = Vec::new();
        if self.peek() != &Tok::Punct(')') {
            loop {
                let pn = self.ident()?;
                self.punct(':')?;
                let t = self.ty()?;
                params.push((pn, t));
                if self.peek() == &Tok::Punct(',') { self.i += 1; } else { break; }
            }
        }
        self.punct(')')?;
        let body = self.block()?;
        Ok(Kernel { name, params, body })
    }

    fn block(&mut self) -> Result<Vec<Stmt>, String> {
        self.punct('{')?;
        let mut v = Vec::new();
        while self.peek() != &Tok::Punct('}') { v.push(self.stmt()?); }
        self.punct('}')?;
        Ok(v)
    }

    fn stmt(&mut self) -> Result<Stmt, String> {
        match self.peek().clone() {
            Tok::Kw(k) if k == "var" => {
                self.i += 1;
                let n = self.ident()?;
                self.eat(&Tok::Op("=".into()))?;
                let e = self.expr()?;
                self.punct(';')?;
                Ok(Stmt::Var(n, e))
            }
            Tok::Kw(k) if k == "if" => {
                self.i += 1;
                let c = self.expr()?;
                let a = self.block()?;
                let b = if self.peek() == &Tok::Kw("else".into()) { self.i += 1; self.block()? } else { Vec::new() };
                Ok(Stmt::If(c, a, b))
            }
            Tok::Kw(k) if k == "while" => {
                self.i += 1;
                let c = self.expr()?;
                let b = self.block()?;
                Ok(Stmt::While(c, b))
            }
            Tok::Kw(k) if k == "return" => {
                self.i += 1;
                if self.peek() == &Tok::Punct(';') {
                    self.i += 1;
                    Ok(Stmt::Return(None))
                } else {
                    let e = self.expr()?;
                    self.punct(';')?;
                    Ok(Stmt::Return(Some(e)))
                }
            }
            Tok::Ident(name) => {
                self.i += 1;
                if self.peek() == &Tok::Punct('(') {
                    let e = self.term_from(name)?;
                    self.punct(';')?;
                    return Ok(Stmt::Expr(e));
                }
                if self.peek() == &Tok::Punct('.') {
                    self.i += 1;
                    let f = self.ident()?;
                    self.eat(&Tok::Op("=".into()))?;
                    let e = self.expr()?;
                    self.punct(';')?;
                    return Ok(Stmt::SetField(name, f, e));
                }
                if self.peek() == &Tok::Punct('[') {
                    self.i += 1;
                    let idx = self.expr()?;
                    self.punct(']')?;
                    let field = if self.peek() == &Tok::Punct('.') {
                        self.i += 1;
                        Some(self.ident()?)
                    } else { None };
                    self.eat(&Tok::Op("=".into()))?;
                    let val = self.expr()?;
                    self.punct(';')?;
                    Ok(Stmt::Store { name, idx, field, val })
                } else {
                    self.eat(&Tok::Op("=".into()))?;
                    let e = self.expr()?;
                    self.punct(';')?;
                    Ok(Stmt::Assign(name, e))
                }
            }
            other => Err(format!("unexpected token in statement: {:?}", other)),
        }
    }

    /// Finish a call whose name was already consumed.
    fn term_from(&mut self, name: String) -> Result<Expr, String> {
        self.punct('(')?;
        let mut args = Vec::new();
        if self.peek() != &Tok::Punct(')') {
            loop {
                args.push(self.expr()?);
                if self.peek() == &Tok::Punct(',') { self.i += 1; } else { break; }
            }
        }
        self.punct(')')?;
        Ok(Expr::Call(name, args))
    }

    fn expr(&mut self) -> Result<Expr, String> {
        let lhs = self.add()?;
        let op = match self.peek() {
            Tok::Op(o) => match o.as_str() {
                "<" => Some(BinOp::Lt), "<=" => Some(BinOp::Le), ">" => Some(BinOp::Gt),
                ">=" => Some(BinOp::Ge), "==" => Some(BinOp::Eq), "!=" => Some(BinOp::Ne),
                _ => None,
            },
            _ => None,
        };
        if let Some(op) = op {
            self.i += 1;
            let rhs = self.add()?;
            return Ok(Expr::Bin(op, Box::new(lhs), Box::new(rhs)));
        }
        Ok(lhs)
    }

    fn add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.mul()?;
        loop {
            let op = match self.peek() {
                Tok::Op(o) if o == "+" => BinOp::Add,
                Tok::Op(o) if o == "-" => BinOp::Sub,
                _ => break,
            };
            self.i += 1;
            let rhs = self.mul()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.term()?;
        loop {
            let op = match self.peek() {
                Tok::Op(o) if o == "*" => BinOp::Mul,
                Tok::Op(o) if o == "/" => BinOp::Div,
                Tok::Op(o) if o == "%" => BinOp::Mod,
                _ => break,
            };
            self.i += 1;
            let rhs = self.term()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn term(&mut self) -> Result<Expr, String> {
        match self.peek().clone() {
            Tok::Int(v) => { self.i += 1; Ok(Expr::Int(v)) }
            Tok::Float(v) => { self.i += 1; Ok(Expr::Float(v)) }
            Tok::Punct('(') => { self.i += 1; let e = self.expr()?; self.punct(')')?; Ok(e) }
            Tok::Op(o) if o == "-" => { self.i += 1; Ok(Expr::Neg(Box::new(self.term()?))) }
            Tok::Ident(n) => {
                self.i += 1;
                if self.peek() == &Tok::Punct('(') {
                    self.i += 1;
                    let mut args = Vec::new();
                    if self.peek() != &Tok::Punct(')') {
                        loop {
                            args.push(self.expr()?);
                            if self.peek() == &Tok::Punct(',') { self.i += 1; } else { break; }
                        }
                    }
                    self.punct(')')?;
                    Ok(Expr::Call(n, args))
                } else if self.peek() == &Tok::Punct('[') {
                    self.i += 1;
                    let idx = self.expr()?;
                    self.punct(']')?;
                    let field = if self.peek() == &Tok::Punct('.') { self.i += 1; Some(self.ident()?) } else { None };
                    Ok(Expr::Index { name: n, idx: Box::new(idx), field })
                } else if self.peek() == &Tok::Punct('.') {
                    self.i += 1;
                    let f = self.ident()?;
                    Ok(Expr::Field(Box::new(Expr::Ident(n)), f))
                } else {
                    Ok(Expr::Ident(n))
                }
            }
            other => Err(format!("unexpected token in expression: {:?}", other)),
        }
    }
}

pub fn parse(src: &str) -> Result<Program, String> {
    let toks = lex(src)?;
    let mut p = P { t: toks, i: 0 };
    let prog = p.program()?;
    if prog.kernels.is_empty() {
        return Err("no kernel found".to_string());
    }
    Ok(prog)
}