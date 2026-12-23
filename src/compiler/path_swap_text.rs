//! Guard (a) of option P: each use of the spelling A in the preprocessed text must be a use
//! that the compiler cannot fold at `-O0`.
//!
//! The check of option P compiles one more time with other spellings, so it finds a value that
//! the compiler folds from the bytes of the path only when the spellings give other values. This
//! guard looks at the text instead, and accepts only known safe shapes (a whitelist): the
//! literal that holds A is a whole string value, given to a function that the text declares and
//! never as `constexpr`, put into a variable that can change, written to a stream, or returned.
//! All other uses are refused. Probes on clang 22 and gcc 13 at `-O0` (plan 08.1-03) show folds
//! in conditions, through `const` arrays and pointers, through `constexpr` functions and lambdas,
//! and through builtin string functions; each of these is refused here.
//!
//! The guard reads tokens only: it does not know types. It is meant to refuse in each doubt.

use std::collections::HashSet;

/// Why a use of `spelling` in the preprocessed `text` may let the compiler fold its bytes into
/// the object, or `None` when each use is a known safe shape.
pub fn refusal(text: &[u8], spelling: &[u8]) -> Option<&'static str> {
    if spelling.is_empty() || memchr::memmem::find(text, spelling).is_none() {
        return None;
    }
    check(text, spelling).err()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Ident,
    Number,
    /// A narrow string literal with no prefix.
    Str,
    /// A string literal with an encoding prefix, or a raw string literal.
    PrefixedStr,
    Char,
    Punct,
}

#[derive(Clone, Copy, Debug)]
struct Token<'a> {
    kind: Kind,
    text: &'a [u8],
}

impl Token<'_> {
    fn is(&self, text: &[u8]) -> bool {
        self.text == text && matches!(self.kind, Kind::Punct | Kind::Ident)
    }

    fn is_punct(&self, set: &[&[u8]]) -> bool {
        self.kind == Kind::Punct && set.contains(&self.text)
    }

    fn is_ident(&self) -> bool {
        self.kind == Kind::Ident
    }
}

/// What a `{` opens.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Brace {
    /// A braced initializer: part of an expression.
    Init,
    /// A namespace, a class or an `extern "C"` block: declarations.
    Decl,
    /// A function body or a compound statement.
    Code,
    /// The body of a lambda.
    Lambda,
}

const PUNCT_3: [&[u8]; 5] = [b"<<=", b">>=", b"...", b"->*", b"<=>"];
const PUNCT_2: [&[u8]; 21] = [
    b"<<", b">>", b"::", b"->", b"==", b"!=", b"<=", b">=", b"&&", b"||", b"++", b"--", b"+=",
    b"-=", b"*=", b"/=", b"%=", b"&=", b"|=", b"^=", b"##",
];
const STRING_PREFIXES: [&[u8]; 9] = [b"L", b"u", b"U", b"u8", b"R", b"LR", b"uR", b"UR", b"u8R"];

/// Words that make a context constant-evaluated, or that read the bytes of a literal.
const CONSTANT_WORDS: [&[u8]; 22] = [
    b"constexpr",
    b"consteval",
    b"constinit",
    b"static_assert",
    b"_Static_assert",
    b"sizeof",
    b"alignof",
    b"_Alignof",
    b"__alignof__",
    b"__alignof",
    b"_Countof",
    b"decltype",
    b"__decltype",
    b"typeof",
    b"__typeof__",
    b"__typeof",
    b"typeof_unqual",
    b"__typeof_unqual__",
    b"case",
    b"template",
    b"requires",
    b"enum",
];

/// Library functions that gcc or clang know as builtins and can fold on a literal.
const BUILTIN_FUNCTIONS: [&[u8]; 26] = [
    b"strlen",
    b"strnlen",
    b"strcmp",
    b"strncmp",
    b"strcasecmp",
    b"strncasecmp",
    b"strchr",
    b"strrchr",
    b"strstr",
    b"strcasestr",
    b"strpbrk",
    b"strspn",
    b"strcspn",
    b"memcmp",
    b"memchr",
    b"memrchr",
    b"rawmemchr",
    b"bcmp",
    b"index",
    b"rindex",
    b"strcoll",
    b"strxfrm",
    b"strcpy",
    b"stpcpy",
    b"strdup",
    b"strndup",
];

/// Words before a `(` that are no function name.
const NOT_NAMES: [&[u8]; 26] = [
    b"__attribute__",
    b"__attribute",
    b"alignas",
    b"_Alignas",
    b"decltype",
    b"__decltype",
    b"noexcept",
    b"throw",
    b"__declspec",
    b"sizeof",
    b"alignof",
    b"if",
    b"while",
    b"for",
    b"switch",
    b"catch",
    b"return",
    b"static_assert",
    b"_Static_assert",
    b"requires",
    b"asm",
    b"__asm__",
    b"__asm",
    b"typeof",
    b"__typeof__",
    b"_Pragma",
];

/// Keywords that cannot be the name of a type or of a variable.
const KEYWORDS: [&[u8]; 43] = [
    b"const",
    b"volatile",
    b"static",
    b"extern",
    b"inline",
    b"thread_local",
    b"_Thread_local",
    b"register",
    b"mutable",
    b"auto",
    b"char",
    b"signed",
    b"unsigned",
    b"short",
    b"int",
    b"long",
    b"float",
    b"double",
    b"bool",
    b"_Bool",
    b"void",
    b"wchar_t",
    b"char8_t",
    b"char16_t",
    b"char32_t",
    b"struct",
    b"class",
    b"union",
    b"typename",
    b"return",
    b"if",
    b"while",
    b"for",
    b"switch",
    b"do",
    b"else",
    b"new",
    b"delete",
    b"throw",
    b"operator",
    b"friend",
    b"virtual",
    b"explicit",
];

/// Words that open an attribute in parentheses.
const ATTRIBUTE_WORDS: [&[u8]; 5] = [
    b"__attribute__",
    b"__attribute",
    b"__declspec",
    b"alignas",
    b"_Alignas",
];

/// Words after a `)` and before the `{` of a function body.
const QUALIFIERS: [&[u8]; 10] = [
    b"const",
    b"volatile",
    b"mutable",
    b"noexcept",
    b"override",
    b"final",
    b"constexpr",
    b"consteval",
    b"&",
    b"&&",
];

/// The tokens of `text`, or why the text cannot be read. A `#` line (a line marker or a pragma)
/// is left out; one that holds `spelling` is a refusal.
fn tokenize<'a>(text: &'a [u8], spelling: &[u8]) -> Result<Vec<Token<'a>>, &'static str> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut line_start = true;
    let ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80;
    while i < text.len() {
        let b = text[i];
        if b == b'\n' {
            line_start = true;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if line_start && b == b'#' {
            let end = memchr::memchr(b'\n', &text[i..]).map_or(text.len(), |n| i + n);
            if memchr::memmem::find(&text[i..end], spelling).is_some() {
                return Err("the spelling is in a line marker or a pragma");
            }
            i = end;
            continue;
        }
        line_start = false;
        let start = i;
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b >= 0x80 {
            while i < text.len() && ident_byte(text[i]) {
                i += 1;
            }
            let word = &text[start..i];
            let quote = text.get(i).copied();
            if matches!(quote, Some(b'"' | b'\'')) && STRING_PREFIXES.contains(&word) {
                if word.ends_with(b"R") {
                    i = raw_string_end(text, i).ok_or("an unterminated raw string")?;
                    out.push(Token {
                        kind: Kind::PrefixedStr,
                        text: &text[start..i],
                    });
                } else {
                    let quote = quote.unwrap_or(b'"');
                    i = quoted_end(text, i, quote).ok_or("an unterminated literal")?;
                    let kind = if quote == b'"' {
                        Kind::PrefixedStr
                    } else {
                        Kind::Char
                    };
                    out.push(Token {
                        kind,
                        text: &text[start..i],
                    });
                }
            } else {
                out.push(Token {
                    kind: Kind::Ident,
                    text: word,
                });
            }
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && text.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            i += 1;
            while i < text.len() {
                let c = text[i];
                let sign =
                    matches!(c, b'+' | b'-') && matches!(text[i - 1], b'e' | b'E' | b'p' | b'P');
                if sign || ident_byte(c) || c == b'.' || c == b'\'' {
                    i += 1;
                } else {
                    break;
                }
            }
            out.push(Token {
                kind: Kind::Number,
                text: &text[start..i],
            });
            continue;
        }
        if b == b'"' || b == b'\'' {
            i = quoted_end(text, i, b).ok_or("an unterminated literal")?;
            let kind = if b == b'"' { Kind::Str } else { Kind::Char };
            out.push(Token {
                kind,
                text: &text[start..i],
            });
            continue;
        }
        let rest = &text[i..];
        let len = if PUNCT_3.iter().any(|p| rest.starts_with(p)) {
            3
        } else if PUNCT_2.iter().any(|p| rest.starts_with(p)) {
            2
        } else {
            1
        };
        i += len;
        out.push(Token {
            kind: Kind::Punct,
            text: &text[start..i],
        });
    }
    Ok(out)
}

/// The end (one past the closing quote) of the literal that opens at `open`.
fn quoted_end(text: &[u8], open: usize, quote: u8) -> Option<usize> {
    let mut i = open + 1;
    while i < text.len() {
        match text[i] {
            b'\\' => i += 2,
            b'\n' => return None,
            c if c == quote => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

/// The end of the raw string `"delim( ... )delim"` that opens at `open`.
fn raw_string_end(text: &[u8], open: usize) -> Option<usize> {
    let paren = open + 1 + memchr::memchr(b'(', &text[open + 1..])?;
    let delim = &text[open + 1..paren];
    let mut close = Vec::with_capacity(delim.len() + 2);
    close.push(b')');
    close.extend_from_slice(delim);
    close.push(b'"');
    let end = memchr::memmem::find(&text[paren..], &close)?;
    Some(paren + end + close.len())
}

/// For each bracket token, the index of its partner.
fn matches(tokens: &[Token<'_>]) -> Result<Vec<usize>, &'static str> {
    let mut out = vec![usize::MAX; tokens.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        if t.kind != Kind::Punct {
            continue;
        }
        let open = match t.text {
            b"(" | b"[" | b"{" => {
                stack.push(i);
                continue;
            }
            b")" => b"(",
            b"]" => b"[",
            b"}" => b"{",
            _ => continue,
        };
        let o = stack.pop().ok_or("unbalanced brackets")?;
        if tokens[o].text != open {
            return Err("unbalanced brackets");
        }
        out[o] = i;
        out[i] = o;
    }
    if stack.is_empty() {
        Ok(out)
    } else {
        Err("unbalanced brackets")
    }
}

fn is_opener(t: &Token<'_>) -> bool {
    t.is_punct(&[b"(", b"[", b"{"])
}

fn is_closer(t: &Token<'_>) -> bool {
    t.is_punct(&[b")", b"]", b"}"])
}

/// The tokens with their partners and the kind of each `{`.
struct Text<'a> {
    t: Vec<Token<'a>>,
    m: Vec<usize>,
    braces: Vec<Brace>,
}

impl<'a> Text<'a> {
    fn new(t: Vec<Token<'a>>) -> Result<Self, &'static str> {
        let m = matches(&t)?;
        let mut text = Text {
            braces: vec![Brace::Init; t.len()],
            t,
            m,
        };
        for i in 0..text.t.len() {
            if text.t[i].is(b"{") {
                text.braces[i] = text.brace_kind(i);
            }
        }
        Ok(text)
    }

    /// True when the `[` at `o` opens a lambda, not a subscript or an attribute.
    fn lambda_intro(&self, o: usize) -> bool {
        if self.t.get(o + 1).is_some_and(|t| t.is(b"[")) {
            return false;
        }
        if o > 0 && self.t[o - 1].is(b"[") {
            return false;
        }
        match o.checked_sub(1).map(|k| self.t[k]) {
            None => true,
            Some(p) => match p.kind {
                Kind::Ident => matches!(p.text, b"return" | b"co_return" | b"throw" | b"case"),
                Kind::Number | Kind::Str | Kind::PrefixedStr | Kind::Char => false,
                Kind::Punct => !p.is_punct(&[b")", b"]"]),
            },
        }
    }

    /// The body after the `)` at `close`: a lambda or a function.
    fn body_after(&self, close: usize) -> Brace {
        let open = self.m[close];
        if open > 0 && self.t[open - 1].is(b"]") && self.lambda_intro(self.m[open - 1]) {
            Brace::Lambda
        } else {
            Brace::Code
        }
    }

    /// True when the `)` at `k` closes `__attribute__(...)`, `__declspec(...)` or `alignas(...)`.
    fn attribute_close(&self, k: usize) -> bool {
        let open = self.m[k];
        open > 0 && self.t[open - 1].is_ident() && ATTRIBUTE_WORDS.contains(&self.t[open - 1].text)
    }

    fn brace_kind(&self, i: usize) -> Brace {
        let Some(p) = i.checked_sub(1).map(|k| self.t[k]) else {
            return Brace::Code;
        };
        match p.kind {
            Kind::Str | Kind::PrefixedStr => return Brace::Decl,
            Kind::Number | Kind::Char => return Brace::Init,
            Kind::Punct if p.is_punct(&[b">", b">>"]) => {}
            // `namespace std __attribute__((x)) {`: the scan below reads the words.
            Kind::Punct if p.is(b")") && self.attribute_close(i - 1) => {}
            Kind::Punct => {
                return match p.text {
                    b")" => self.body_after(i - 1),
                    b"]" => {
                        if self.lambda_intro(self.m[i - 1]) {
                            Brace::Lambda
                        } else {
                            Brace::Init
                        }
                    }
                    b";" | b"{" | b"}" | b":" => Brace::Code,
                    b"&" | b"&&" if i >= 2 && self.t[i - 2].is(b")") => self.body_after(i - 2),
                    _ => Brace::Init,
                };
            }
            Kind::Ident => {}
        }
        if p.is_ident() && matches!(p.text, b"else" | b"do" | b"try") {
            return Brace::Code;
        }
        // Back over the words before the `{`: a class key gives declarations, qualifiers or a
        // trailing return type after a `)` give a body.
        let mut k = i;
        let mut trailing = false;
        let mut only_qualifiers = true;
        while k > 0 {
            k -= 1;
            let t = self.t[k];
            if t.is_ident() && matches!(t.text, b"struct" | b"class" | b"union" | b"namespace") {
                return Brace::Decl;
            }
            if t.is_ident() && t.text == b"enum" {
                return Brace::Decl;
            }
            if t.is(b"->") {
                trailing = true;
                continue;
            }
            if t.is(b")") {
                let open = self.m[k];
                if self.attribute_close(k) {
                    // `namespace __attribute__((x)) std {`: go on before the attribute.
                    k = open - 1;
                    continue;
                }
                return if trailing || only_qualifiers {
                    self.body_after(k)
                } else {
                    Brace::Init
                };
            }
            if t.is(b"]") && k > 0 && self.t[k - 1].is(b"]") {
                // `struct [[nodiscard]] X {`: go on before the attribute.
                k = self.m[k - 1];
                continue;
            }
            if t.is_ident() {
                if !QUALIFIERS.contains(&t.text) {
                    only_qualifiers = false;
                }
                continue;
            }
            if t.kind == Kind::Number || t.is_punct(&[b"::", b"<", b">", b">>", b",", b":", b"*"]) {
                only_qualifiers = false;
                continue;
            }
            if t.is_punct(&[b"&", b"&&"]) {
                continue;
            }
            break;
        }
        Brace::Init
    }

    fn is_block(&self, i: usize) -> bool {
        self.t[i].is(b"{") && self.braces[i] != Brace::Init
    }

    /// True when the `:` at `k` ends a label (`case X:`, `default:`, an access specifier).
    fn label_end(&self, k: usize) -> bool {
        let before = |n: usize| k.checked_sub(n).map(|j| self.t[j]);
        if before(1).is_some_and(|t| {
            t.is_ident() && matches!(t.text, b"default" | b"public" | b"private" | b"protected")
        }) {
            return true;
        }
        for n in 2..6 {
            match before(n) {
                Some(t) if t.is_ident() && t.text == b"case" => return true,
                Some(t) if t.is_punct(&[b"?", b";", b"{", b"}"]) => return false,
                Some(_) => {}
                None => return false,
            }
        }
        false
    }

    /// The first token of the statement that holds the token at `from`.
    fn statement_start(&self, from: usize) -> usize {
        let mut k = from;
        while k > 0 {
            let j = k - 1;
            let t = self.t[j];
            if t.is(b";") || (t.is(b":") && self.label_end(j)) {
                return k;
            }
            if t.is(b"}") {
                if self.is_block(self.m[j]) {
                    return k;
                }
                k = self.m[j];
                continue;
            }
            if t.is_punct(&[b")", b"]"]) {
                k = self.m[j];
                continue;
            }
            if t.is(b"{") && self.is_block(j) {
                return k;
            }
            k = j;
        }
        0
    }

    /// One past the last token of the statement that holds the token at `from`.
    fn statement_end(&self, from: usize) -> usize {
        let mut k = from;
        while k < self.t.len() {
            let t = self.t[k];
            if t.is(b";") {
                return k;
            }
            if is_opener(&t) {
                if self.is_block(k) {
                    return k;
                }
                k = self.m[k] + 1;
                continue;
            }
            if t.is(b"}") && self.is_block(self.m[k]) {
                return k;
            }
            k += 1;
        }
        k
    }

    /// The bracket that holds the token at `from`, if any.
    fn enclosing(&self, from: usize) -> Option<usize> {
        let mut k = from;
        while k > 0 {
            let j = k - 1;
            let t = self.t[j];
            if is_closer(&t) {
                k = self.m[j];
                continue;
            }
            if is_opener(&t) {
                return Some(j);
            }
            k = j;
        }
        None
    }
}

/// The names that the text declares as functions (and constructors), and those of them that
/// are `constexpr` or `consteval` at least one time.
struct Names {
    functions: HashSet<Vec<u8>>,
    constexpr: HashSet<Vec<u8>>,
}

/// The name of the function that `head` declares or defines: the word before its first `(`
/// at depth 0, when no `=` comes before it.
fn function_name(head: &[Token<'_>]) -> Option<Vec<u8>> {
    let head = without_template_heads(head);
    let mut depth = 0usize;
    for (k, t) in head.iter().enumerate() {
        if t.is(b"=") && depth == 0 {
            return None;
        }
        if t.is_punct(&[b"[", b"{"]) {
            depth += 1;
        } else if t.is_punct(&[b"]", b"}"]) {
            depth = depth.saturating_sub(1);
        } else if t.is(b"(") {
            if depth == 0 && k > 0 {
                let p = head[k - 1];
                if p.is_ident() && p.text == b"operator" {
                    return Some(b"operator()".to_vec());
                }
                if p.kind == Kind::Punct && k > 1 && head[k - 2].is(b"operator") {
                    return Some([&b"operator"[..], p.text].concat());
                }
                if p.is_ident() && !NOT_NAMES.contains(&p.text) {
                    return Some(p.text.to_vec());
                }
            }
            depth += 1;
        } else if t.is(b")") {
            depth = depth.saturating_sub(1);
        }
    }
    None
}

/// `head` after its `template <...>` parameter lists, whose default arguments hold `=`.
fn without_template_heads<'a, 'b>(mut head: &'b [Token<'a>]) -> &'b [Token<'a>] {
    while head.len() > 1 && head[0].is(b"template") && head[1].is(b"<") {
        let mut angles = 0usize;
        let mut depth = 0usize;
        let mut end = head.len();
        for (k, t) in head.iter().enumerate().skip(1) {
            if is_opener(t) {
                depth += 1;
            } else if is_closer(t) {
                depth = depth.saturating_sub(1);
            } else if depth == 0 && t.is(b"<") {
                angles += 1;
            } else if depth == 0 && t.is(b">") {
                angles = angles.saturating_sub(1);
            } else if depth == 0 && t.is(b">>") {
                angles = angles.saturating_sub(2);
            }
            if angles == 0 {
                end = k + 1;
                break;
            }
        }
        head = &head[end.min(head.len())..];
    }
    head
}

fn has_word(tokens: &[Token<'_>], words: &[&[u8]]) -> bool {
    tokens
        .iter()
        .any(|t| t.is_ident() && words.contains(&t.text))
}

impl Names {
    fn of(text: &Text<'_>) -> Names {
        let t = &text.t;
        let mut names = Names {
            functions: HashSet::new(),
            constexpr: HashSet::new(),
        };
        let mut aliases: Vec<(Vec<u8>, Vec<Vec<u8>>)> = Vec::new();
        // The name of each open class.
        let mut classes: Vec<Option<Vec<u8>>> = Vec::new();
        // The open brackets, with the kind of each brace; the start of the statement.
        let mut stack: Vec<(usize, Brace)> = Vec::new();
        let mut start = 0;
        let decl_scope = |stack: &[(usize, Brace)]| {
            stack
                .iter()
                .all(|(o, kind)| t[*o].is(b"{") && *kind == Brace::Decl)
        };
        let add = |head: &[Token<'_>], names: &mut Names| {
            if let Some(name) = function_name(head) {
                if has_word(head, &[b"constexpr", b"consteval"]) {
                    names.constexpr.insert(name.clone());
                }
                names.functions.insert(name);
            }
        };
        for i in 0..t.len() {
            let tok = t[i];
            if tok.kind != Kind::Punct {
                continue;
            }
            match tok.text {
                b"{" => {
                    let kind = text.braces[i];
                    let mut class = None;
                    if kind != Brace::Init {
                        if kind == Brace::Code && decl_scope(&stack) {
                            add(&t[start..i], &mut names);
                        }
                        if kind == Brace::Decl {
                            class = class_name(&t[start..i]);
                        }
                        start = i + 1;
                    }
                    stack.push((i, kind));
                    classes.push(class);
                }
                b"(" | b"[" => {
                    stack.push((i, Brace::Init));
                    classes.push(None);
                }
                b"}" => {
                    classes.pop();
                    if let Some((_, kind)) = stack.pop()
                        && kind != Brace::Init
                    {
                        start = i + 1;
                    }
                }
                b")" | b"]" => {
                    stack.pop();
                    classes.pop();
                }
                b";" if decl_scope(&stack) => {
                    let stmt = &t[start..i];
                    if inherits_constructors(stmt)
                        && let Some(Some(class)) = classes.last()
                    {
                        // An inherited constructor can be `constexpr`.
                        names.constexpr.insert(class.clone());
                        names.functions.insert(class.clone());
                    }
                    if let Some(alias) = alias_of(stmt) {
                        aliases.push(alias);
                    } else {
                        add(stmt, &mut names);
                    }
                    start = i + 1;
                }
                b";" if stack
                    .last()
                    .is_none_or(|(o, kind)| t[*o].is(b"{") && *kind != Brace::Init) =>
                {
                    start = i + 1;
                }
                b":" if decl_scope(&stack) && text.label_end(i) => start = i + 1,
                _ => {}
            }
        }
        // Aliases follow their targets.
        loop {
            let mut changed = false;
            for (name, target) in &aliases {
                if target.iter().any(|w| names.constexpr.contains(w))
                    && names.constexpr.insert(name.clone())
                {
                    changed = true;
                }
                if target.iter().any(|w| names.functions.contains(w))
                    && names.functions.insert(name.clone())
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        names
    }
}

/// The name of the class that a head (`struct X : Y`) opens, if any.
fn class_name(head: &[Token<'_>]) -> Option<Vec<u8>> {
    let key = head
        .iter()
        .position(|t| t.is_ident() && matches!(t.text, b"struct" | b"class" | b"union"))?;
    let mut k = key + 1;
    while k < head.len() {
        let t = head[k];
        if t.is_ident() && ATTRIBUTE_WORDS.contains(&t.text) {
            // Skip `__attribute__((...))`.
            k += 1;
            let mut depth = 0usize;
            while k < head.len() {
                if head[k].is(b"(") {
                    depth += 1;
                } else if head[k].is(b")") {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        break;
                    }
                }
                k += 1;
            }
        } else if t.is_ident() {
            return Some(t.text.to_vec());
        } else if !t.is_punct(&[b"[", b"]", b")"]) {
            return None;
        }
        k += 1;
    }
    None
}

/// True when `stmt` is `using A::B;` with `B` the last name of `A` (`using Base::Base;`).
fn inherits_constructors(stmt: &[Token<'_>]) -> bool {
    if !stmt.first().is_some_and(|t| t.is(b"using")) || stmt.iter().any(|t| t.is(b"=")) {
        return false;
    }
    let idents: Vec<&[u8]> = stmt
        .iter()
        .filter(|t| t.is_ident() && t.text != b"using" && t.text != b"typename")
        .map(|t| t.text)
        .collect();
    let n = idents.len();
    n >= 2 && (idents[n - 1] == idents[n - 2] || stmt.iter().any(|t| t.is(b">")))
}

/// The name and the words of the target of an alias declaration (`using X = ...;` or
/// `typedef ... X;`).
fn alias_of(stmt: &[Token<'_>]) -> Option<(Vec<u8>, Vec<Vec<u8>>)> {
    let words = |ts: &[Token<'_>]| -> Vec<Vec<u8>> {
        ts.iter()
            .filter(|t| t.is_ident())
            .map(|t| t.text.to_vec())
            .collect()
    };
    let first = stmt.iter().position(|t| !t.is(b"template"))?;
    let stmt_from = if stmt.first()?.is(b"template") {
        // `template <...> using X = ...;`: the alias starts at `using`.
        stmt.iter().position(|t| t.is(b"using"))?
    } else {
        first
    };
    let stmt = &stmt[stmt_from..];
    if stmt.first()?.is(b"using") {
        let eq = stmt.iter().position(|t| t.is(b"="))?;
        let name = stmt.get(1).filter(|t| t.is_ident() && eq == 2)?;
        return Some((name.text.to_vec(), words(&stmt[eq + 1..])));
    }
    if stmt.iter().any(|t| t.is(b"typedef")) && !stmt.iter().any(|t| t.is(b"(")) {
        let name = stmt.iter().rev().find(|t| t.is_ident())?;
        let target = words(stmt)
            .into_iter()
            .filter(|w| w != name.text && w != b"typedef")
            .collect();
        return Some((name.text.to_vec(), target));
    }
    None
}

const PREV_OK: [&[u8]; 5] = [b"(", b"{", b",", b"=", b"<<"];
const NEXT_OK: [&[u8]; 5] = [b")", b"}", b",", b";", b"<<"];

fn before_ok(t: Option<&Token<'_>>) -> bool {
    t.is_some_and(|t| t.is_punct(&PREV_OK) || (t.is_ident() && t.text == b"return"))
}

fn after_ok(t: Option<&Token<'_>>) -> bool {
    t.is_some_and(|t| t.is_punct(&NEXT_OK))
}

fn check(text: &[u8], spelling: &[u8]) -> Result<(), &'static str> {
    let tokens = tokenize(text, spelling)?;
    let text = Text::new(tokens)?;
    let holds = |t: &Token<'_>| memchr::memmem::find(t.text, spelling).is_some();
    let mut names = None;
    let mut i = 0;
    while i < text.t.len() {
        let tok = text.t[i];
        if !holds(&tok) {
            i += 1;
            continue;
        }
        if !matches!(tok.kind, Kind::Str | Kind::PrefixedStr) {
            return Err("the spelling is in a token that is not a string literal");
        }
        // The run of adjacent literals that the compiler joins.
        let mut start = i;
        while start > 0 && matches!(text.t[start - 1].kind, Kind::Str | Kind::PrefixedStr) {
            start -= 1;
        }
        let mut end = i;
        while end + 1 < text.t.len()
            && matches!(text.t[end + 1].kind, Kind::Str | Kind::PrefixedStr)
        {
            end += 1;
        }
        if text.t[start..=end]
            .iter()
            .any(|t| t.kind == Kind::PrefixedStr)
        {
            return Err("a wide, UTF or raw literal holds the spelling");
        }
        let names = names.get_or_insert_with(|| Names::of(&text));
        use_of(&text, names, start, end)?;
        i = end + 1;
    }
    Ok(())
}

/// Whether the literal run `start..=end` is used only as a whole string value.
fn use_of(text: &Text<'_>, names: &Names, start: usize, end: usize) -> Result<(), &'static str> {
    let t = &text.t;
    let after = t.get(end + 1);
    if after.is_some_and(Token::is_ident) {
        return Err("a literal suffix");
    }
    // `sizeof(L)` reads only the length, and A has the same length in each folder.
    let size_only = start >= 2
        && t[start - 1].is(b"(")
        && t[start - 2].is_ident()
        && t[start - 2].text == b"sizeof"
        && after.is_some_and(|a| a.is(b")"));
    if size_only {
        return Ok(());
    }
    if !before_ok(start.checked_sub(1).map(|k| &t[k])) || !after_ok(after) {
        return Err("the literal is not used as a whole string value");
    }
    // The statement and the heads of the blocks around it.
    let stmt_start = text.statement_start(start);
    let stmt_end = text.statement_end(end + 1);
    let stmt = &t[stmt_start..stmt_end];
    constant_words(stmt)?;
    let mut k = stmt_start;
    while let Some(o) = text.enclosing(k) {
        if text.is_block(o) {
            if text.braces[o] == Brace::Lambda {
                return Err("the literal is in a lambda");
            }
            constant_words(&t[text.statement_start(o)..o])?;
        }
        k = o;
    }
    // From the literal out to the statement: each bracket that holds it. A braced list can
    // make an aggregate, whose default member initializers can read the bytes, so a braced list
    // is accepted only as the value of a variable of a known type.
    let mut cur = start;
    let mut braced = false;
    loop {
        let o = match text.enclosing(cur) {
            Some(o) if o >= stmt_start => o,
            _ => return statement_use(text, names, stmt_start, cur, stmt_end, braced),
        };
        let before = o.checked_sub(1).map(|k| &t[k]);
        let transparent = before_ok(before);
        if t[o].is(b"[") {
            return Err("the literal is in brackets");
        }
        if transparent {
            // A parenthesized expression or a braced list: what is around it counts.
            if !after_ok(t.get(text.m[o] + 1)) {
                return Err("the literal is not used as a whole string value");
            }
            braced |= t[o].is(b"{");
            cur = o;
            continue;
        }
        let Some(callee) = before.filter(|b| b.is_ident()) else {
            return Err("a call of a value that is not a named function");
        };
        if KEYWORDS.contains(&callee.text) || NOT_NAMES.contains(&callee.text) {
            return Err("the literal is in a condition or an operator");
        }
        // `T x(L)` or `T x{L}`: a declaration of a variable `x` of type `T`.
        let qualified = o >= 2 && t[o - 2].is_punct(&[b"::", b".", b"->"]);
        let declarator = !qualified
            && !names.functions.contains(callee.text)
            && o >= 2
            && (t[o - 2].is_punct(&[b">", b"*", b"&", b"&&"])
                || (t[o - 2].is_ident()
                    && !matches!(
                        t[o - 2].text,
                        b"return" | b"else" | b"do" | b"case" | b"goto" | b"new" | b"throw"
                    )));
        if declarator {
            return declared(text, names, stmt_start, o);
        }
        if braced {
            return Err("a braced list is given to a call");
        }
        return function_ok(names, callee.text);
    }
}

/// The call of (or the construction by) `name` takes the literal. Its result is not a constant,
/// so what is done with it is no fold of the bytes.
fn function_ok(names: &Names, name: &[u8]) -> Result<(), &'static str> {
    if BUILTIN_FUNCTIONS.contains(&name) || name.starts_with(b"__builtin") {
        return Err("a builtin string function takes the literal");
    }
    if names.constexpr.contains(name) {
        return Err("a constexpr function or class takes the literal");
    }
    if !names.functions.contains(name) {
        return Err("the text declares no function of that name");
    }
    Ok(())
}

fn constant_words(tokens: &[Token<'_>]) -> Result<(), &'static str> {
    for (k, t) in tokens.iter().enumerate() {
        if !t.is_ident() {
            continue;
        }
        if CONSTANT_WORDS.contains(&t.text) || t.text.starts_with(b"__builtin") {
            return Err("a constant-evaluated context");
        }
        if t.text == b"noexcept" && tokens.get(k + 1).is_some_and(|n| n.is(b"(")) {
            return Err("a constant-evaluated context");
        }
    }
    Ok(())
}

/// The literal (inside `cur..`) is at the level of its statement: `return`, a stream, or the
/// value after the `=` of a variable or an assignment.
fn statement_use(
    text: &Text<'_>,
    names: &Names,
    stmt_start: usize,
    cur: usize,
    stmt_end: usize,
    braced: bool,
) -> Result<(), &'static str> {
    let t = &text.t;
    // The last `=` at the level of the statement, before the literal.
    let mut eq = None;
    let mut k = stmt_start;
    while k < cur {
        if is_opener(&t[k]) {
            k = text.m[k] + 1;
            continue;
        }
        if t[k].is(b"=") {
            eq = Some(k);
        }
        k += 1;
    }
    let Some(eq) = eq else {
        return if braced {
            Err("a braced list of no known type")
        } else {
            Ok(())
        };
    };
    if t[eq..stmt_end].iter().any(|t| t.is(b"<<")) {
        return Err("the value of a stream or a shift is kept");
    }
    declared(text, names, stmt_start, eq)
}

/// The variable that `t[start..end]` declares (or names) takes the literal. It must be able to
/// change: the compiler reads a `const` object at compile time.
fn declared(text: &Text<'_>, names: &Names, start: usize, end: usize) -> Result<(), &'static str> {
    let decl = &text.t[start..end];
    // `a.b = L` or `a->b = L`: an assignment to a member, which can change.
    if decl.iter().any(|t| t.is_punct(&[b".", b"->"])) {
        return Ok(());
    }
    let mut depth = 0usize;
    let mut angles = 0usize;
    let mut first_star = None;
    let mut consts = Vec::new();
    let mut words = Vec::new();
    for (k, t) in decl.iter().enumerate() {
        if is_opener(t) {
            depth += 1;
        } else if is_closer(t) {
            depth = depth.saturating_sub(1);
        }
        if depth > 0 {
            continue;
        }
        if t.is(b"<") {
            angles += 1;
        } else if t.is(b">") {
            angles = angles.saturating_sub(1);
        } else if t.is(b">>") {
            angles = angles.saturating_sub(2);
        }
        if angles > 0 {
            if t.is_ident() && names.constexpr.contains(t.text) {
                return Err("the type of the variable is a constexpr class");
            }
            continue;
        }
        if t.is_punct(&[b"&", b"&&"]) {
            return Err("a reference takes the literal");
        }
        if t.is(b"*") && first_star.is_none() {
            first_star = Some(k);
        }
        if t.is_ident() && t.text == b"const" {
            consts.push(k);
        }
        if t.is_ident() && !KEYWORDS.contains(&t.text) {
            words.push(t.text);
        }
    }
    let constant = match first_star {
        None => !consts.is_empty(),
        Some(star) => consts.iter().any(|&c| c > star),
    };
    if constant {
        return Err("a const variable takes the literal");
    }
    // The last word is the name of the variable; the others name its type.
    words.pop();
    if words.iter().any(|w| names.constexpr.contains(*w)) {
        return Err("the type of the variable is a constexpr class");
    }
    // A class must have a constructor that the text declares: an aggregate can read the bytes
    // in its default member initializers, and an inherited constructor can be `constexpr`.
    if first_star.is_none()
        && let Some(class) = words.last()
        && !names.functions.contains(*class)
    {
        return Err("the type of the variable has no constructor that the text declares");
    }
    Ok(())
}

#[cfg(test)]
mod test {
    use super::*;

    const A: &str = "/././././././././root/p";

    /// Declarations that the cases use, as a header would give them.
    const PRELUDE: &str = r#"
# 1 "/root/p/prelude.h"
int strcmp(const char *, const char *);
void f(const char *);
void f2(int, const char *);
int exists(int);
constexpr bool c(const char *p) { return p[0] == 'w'; }
consteval int ce(const char *p) { return p[0]; }
namespace sv __attribute__((visibility("default"))) { struct Q { Q(const char *); }; }
namespace fs { class path { public: template <class S, class = int> path(S const &s, int f = 0) : p(s) {} path operator/(const char *) const; }; }
namespace cx { class cpath { public: constexpr cpath(const char *p) : w(p[0]) {} char w; }; }
struct E { constexpr E(const char *p) : w(p[0]) {} char w; };
using EA = E;
typedef fs::path P2;
template <class T> struct X {};
struct O { O &operator<<(const char *); };
struct W { const char *p; bool w = p[0] == 'w'; };
struct D : E { using E::E; D(int); };
struct G { G(const char *); };
void show(W);
"#;

    fn text(body: &str) -> Vec<u8> {
        format!(
            "{PRELUDE}# 20 \"/root/p/w.cpp\"\n{}\n",
            body.replace("@", A)
        )
        .into_bytes()
    }

    fn check(body: &str) -> Option<&'static str> {
        refusal(&text(body), A.as_bytes())
    }

    #[test]
    fn whole_string_uses_are_accepted() {
        let cases = [
            r#"void g() { f("@/data"); }"#,
            r#"void g() { f("@" "/data"); }"#,
            r#"void g() { f2(1, "@/data"); }"#,
            r#"void g() { fs::path p = fs::path{"@/data"} / "x"; }"#,
            r#"void g() { sv::Q q("@"); }"#,
            r#"void g() { fs::path p("@"); }"#,
            r#"void g() { fs::path p{"@"}; }"#,
            r#"void g() { const char *p("@"); f(p); }"#,
            r#"void g() { P2 p = P2("@"); }"#,
            r#"void g() { fs::path("@").operator/("x"); }"#,
            r#"void g(O &o) { o << "@/data" << "\n"; }"#,
            r#"const char *d = "@/data";"#,
            r#"char const *d = "@/data";"#,
            r#"static char buf[] = "@/data";"#,
            r#"const char *dir() { return "@/data"; }"#,
            r#"void g() { const char *p; p = "@"; f(p); }"#,
            r#"void g() { if (exists(fs::path{"@"} == 0)) {} }"#,
            r#"namespace __attribute__((x)) n { void g() { f("@"); } }"#,
            r#"template <class T> struct __attribute__((x)) H<X<T>> { void h(); }; void g() { f("@"); }"#,
            r#"void g() { const char *a[] = { "@/a", "@/b" }; f(a[0]); }"#,
            r#"static G gv = "@";"#,
            r#"struct C { const char *p; }; void g(C &c, C *d) { c.p = "@"; d->p = "@"; }"#,
            r#"void g() { G gv("@"); G gw{"@"}; G gx = G("@"); }"#,
        ];
        for case in cases {
            assert_eq!(check(case), None, "{case}");
        }
        // The length only: A has the same length in each folder.
        assert_eq!(check(r#"int n = sizeof("@");"#), None);
        assert_eq!(check(r#"static_assert(sizeof("@") > 1, "x");"#), None);
        // No use at all, and a raw root in a line marker.
        assert_eq!(check("int x;"), None);
    }

    #[test]
    fn each_use_that_can_fold_is_refused() {
        let cases = [
            // The bytes, directly.
            r#"int g() { return "@"[3] == 'w'; }"#,
            r#"int g() { return 3["@"] == 'w'; }"#,
            r#"int g() { return *"@" == '/'; }"#,
            r#"void g() { f("@" + 3); }"#,
            r#"int g() { return "@" ? 1 : 2; }"#,
            r#"void g(int b) { f(b ? "@" : "x"); }"#,
            // Constant evaluation.
            r#"constexpr const char *d = "@";"#,
            r#"constinit const char *d = "@";"#,
            r#"static_assert(c("@"), "x");"#,
            r#"int n = sizeof("@" + 1);"#,
            r#"int g() { if constexpr (c("@")) return 1; return 2; }"#,
            r#"X<"@"> x;"#,
            r#"template <class T> void t() { f("@"); }"#,
            r#"enum { N = c("@") };"#,
            r#"auto l = [] { f("@"); };"#,
            r#"void g() { [](const char *p) { f(p); }("@"); }"#,
            // Calls that can fold.
            r#"int g() { return c("@") ? 7 : 3; }"#,
            r#"int g() { return ce("@"); }"#,
            r#"int g() { return strcmp("@", "x"); }"#,
            r#"int g() { return __builtin_strlen("@"); }"#,
            r#"void g() { undeclared("@"); }"#,
            r#"void g() { cx::cpath p{"@"}; }"#,
            r#"void g() { auto p = cx::cpath("@"); }"#,
            r#"void g() { auto p = cx::cpath{"@"}; }"#,
            r#"void g() { fs::nothing("@"); }"#,
            r#"void g() { f<int>("@"); }"#,
            r#"void g() { (f)("@"); }"#,
            r#"void g(fs::path q) { q.find("@"); }"#,
            r#"int g() { if ("@") return 1; return 2; }"#,
            r#"void g(O &o) { auto r = o << "@"; }"#,
            // Variables that the compiler can read.
            r#"const char d[] = "@";"#,
            r#"void g() { const char d[] = "@"; f(d); }"#,
            r#"const char *const d = "@";"#,
            r#"void g() { const char *const &r = "@"; }"#,
            r#"static EA e = "@";"#,
            r#"static E e = "@";"#,
            r#"void g() { E e{"@"}; }"#,
            r#"struct S { const char *p; }; static const S s = { "@" };"#,
            // A class that the text gives no constructor of its own: an aggregate (its default
            // member initializers can read the bytes) or inherited constructors.
            r#"struct S { const char *p; }; static S s = { "@" };"#,
            r#"static W v = { "@" };"#,
            r#"void g() { W v{"@"}; }"#,
            r#"void g() { W v = W{"@"}; }"#,
            r#"void g() { show({"@"}); }"#,
            r#"void g() { show(W{"@"}); }"#,
            r#"W g() { return {"@"}; }"#,
            r#"static D d = "@";"#,
            r#"void g() { D d("@"); }"#,
            r#"void g() { f2(1, {"@"}); }"#,
            // Literal forms.
            r#"auto s = "@"_x;"#,
            r#"const wchar_t *w = L"@";"#,
            r#"const char *u = u8"@";"#,
            r#"const char *r = R"(@)";"#,
            "const char *d = \"@\";\n#pragma message(\"@\")",
        ];
        for case in cases {
            assert!(check(case).is_some(), "{case}");
        }
    }

    #[test]
    fn the_spelling_in_a_line_marker_is_refused() {
        let body = "# 1 \"@/x.h\"\nint x;";
        assert!(check(body).is_some());
    }

    #[test]
    fn unbalanced_text_is_refused() {
        assert!(check(r#"void g() { f("@"); "#).is_some());
        assert!(check(r#"void g() { f("@")); }"#).is_some());
    }
}
