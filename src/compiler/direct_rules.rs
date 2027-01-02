//! Whether a C/C++ compile may use preprocessor cache mode (direct mode).
//!
//! One [`Decision`] per compile. It starts allowed and can only go down: the first rule that
//! refuses the compile stays, and nothing makes it allowed again. A refused compile reads no
//! direct entry and writes none. Anything that is not proven safe is refused: the compile then
//! runs the preprocessor, as with direct mode off.
//!
//! The rule names are the keys of the per-rule counts (`direct_not_allowed` in slicecache).

use std::ffi::OsStr;
use std::path::Path;

/// A flag that is not on the allow list ([`argument_allowed`]), or a language or a compiler
/// that direct mode does not model.
pub const FLAG: &str = "flag";
/// A precompiled header next to an `-include` file: the compiler may read it in place of the
/// file.
pub const PCH: &str = "pch";
/// `__TIME__`, `__DATE__` or `__TIMESTAMP__` in an argument, the source or an include.
pub const TIME_MACRO: &str = "time_macro";
/// `#embed` or `__has_embed`: the preprocessed text does not name the embedded file.
pub const EMBED: &str = "embed";
/// `.incbin` in the text: the assembler reads a file that no line marker names.
pub const INCBIN: &str = "incbin";
/// A `__has_include` probe that cannot be recorded.
pub const PROBE: &str = "probe";
/// An include that the entry cannot record: it cannot be read, it is not a regular file, or
/// the text cannot be parsed for its includes.
pub const INCLUDE_NOT_MODELLED: &str = "include_not_modelled";
/// An include that changed so lately that its time stamp cannot show a later change.
pub const TOO_NEW: &str = "too_new";
/// A `-D` value with a path goes into the key as written (rule K).
pub const PATH_DEFINE: &str = "path_define";
/// A basedir is left in the preprocessed text.
pub const BASEDIR_IN_TEXT: &str = "basedir_in_text";
/// `SCCACHE_DIRECT=false` in the environment of the compile.
pub const OFF: &str = "off";
/// `DEPENDENCIES_OUTPUT` or `SUNPRO_DEPENDENCIES` in the environment of the compile: GCC
/// writes a dependency file while it preprocesses, and a direct hit skips the preprocessor.
pub const DEPENDENCY_ENV: &str = "dependency_env";
/// The variables of [`DEPENDENCY_ENV`].
pub const DEPENDENCY_ENV_VARS: [&str; 2] = ["DEPENDENCIES_OUTPUT", "SUNPRO_DEPENDENCIES"];

/// The answer for one compile: allowed, or refused by the first rule that said no.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Decision(Option<&'static str>);

impl Decision {
    /// A compile that no rule has refused yet.
    pub fn allowed() -> Self {
        Decision(None)
    }

    pub fn is_allowed(self) -> bool {
        self.0.is_none()
    }

    /// The rule that refused the compile.
    pub fn rule(self) -> Option<&'static str> {
        self.0
    }

    /// Refuse the compile with `rule`. True only for the first refusal, so that the caller
    /// counts each compile one time; a later refusal keeps the first rule.
    pub fn refuse(&mut self, rule: &'static str) -> bool {
        if self.0.is_some() {
            return false;
        }
        self.0 = Some(rule);
        true
    }
}

/// How an entry of [`ARGUMENTS`] judges an argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Allowed: the flag of exactly this name, with any value.
    Allow,
    /// Allowed: any argument that starts with this text.
    AllowPrefix,
    /// Refused: the flag of exactly this name.
    Deny,
    /// Refused: any argument that starts with this text.
    DenyPrefix,
    /// `-I`, `-iquote`, `-isystem`, `-idirafter`: allowed, but not for a header map (`.hmap`),
    /// which direct mode does not model.
    IncludeDir,
    /// `-x`: allowed for the languages that direct mode models.
    Language,
}

use Kind::*;

/// The allow list of direct mode, sorted by text. An argument takes the entry with the
/// longest text that matches it, so `-fpch-` wins over `-f`. An argument that no entry
/// matches is refused. The text of a flag with a value is its name (`-I`, `-include`); the
/// text of a flag that sccache does not know is the whole argument (`-O2`, `-Wall`).
const ARGUMENTS: &[(&str, Kind)] = &[
    ("--embed-dir", DenyPrefix),
    ("--save-temps", DenyPrefix),
    ("--sysroot", Allow),
    ("--target", Allow),
    ("--target=", AllowPrefix),
    ("--vfsoverlay", Deny),
    ("-D", Allow),
    ("-F", Deny),
    ("-H", Deny),
    ("-I", IncludeDir),
    ("-MD", Allow),
    ("-MF", Allow),
    ("-MG", Deny),
    ("-MMD", Allow),
    ("-MP", Allow),
    ("-MQ", Allow),
    ("-MT", Allow),
    ("-O", AllowPrefix),
    ("-U", Allow),
    ("-W", AllowPrefix),
    ("-Wp", Deny),
    ("-Wp,", DenyPrefix),
    ("-Xclang", Deny),
    ("-Xpreprocessor", Deny),
    ("-arch", Allow),
    ("-c", Allow),
    // A link flag of the Darwin driver: Clang passes nothing of it to the compiler (cc1).
    ("-dynamic", Allow),
    ("-emit-pch", Deny),
    ("-f", AllowPrefix),
    ("-fbuiltin-module-map", Deny),
    ("-fcxx-modules", Deny),
    ("-fimplicit-modules", Deny),
    ("-fmodule-", DenyPrefix),
    ("-fmodules", DenyPrefix),
    ("-fpch-", DenyPrefix),
    ("-fprebuilt-", DenyPrefix),
    ("-g", AllowPrefix),
    ("-gcc-toolchain", Deny),
    ("-idirafter", IncludeDir),
    ("-iframework", Deny),
    ("-imacros", Allow),
    ("-include", Allow),
    ("-include-pch", Deny),
    ("-iprefix", Deny),
    ("-iquote", IncludeDir),
    ("-isysroot", Allow),
    ("-isystem", IncludeDir),
    ("-ivfsoverlay", Deny),
    ("-iwithprefix", DenyPrefix),
    ("-iwithsysroot", Deny),
    ("-m", AllowPrefix),
    ("-o", Allow),
    ("-pedantic", AllowPrefix),
    ("-pipe", Allow),
    ("-pthread", Allow),
    ("-save-temps", DenyPrefix),
    ("-std", Allow),
    ("-stdlib", Allow),
    ("-target", Allow),
    ("-w", Allow),
    ("-x", Language),
    ("@", DenyPrefix),
];

/// The values of `-x` that direct mode models. Header and module builds are not among them.
const LANGUAGES: &[&str] = &[
    "assembler-with-cpp",
    "c",
    "c++",
    "objective-c",
    "objective-c++",
];

/// Whether direct mode allows the argument with the text `text` (the name of a flag with a
/// value, or the whole argument) and the value `value` (of a flag with a value).
pub fn argument_allowed(text: &OsStr, value: Option<&OsStr>) -> bool {
    let Some(text) = text.to_str() else {
        return false;
    };
    let matches = |(entry, kind): &&(&str, Kind)| match kind {
        Allow | Deny | IncludeDir | Language => text == *entry,
        AllowPrefix | DenyPrefix => text.starts_with(entry),
    };
    let Some((_, kind)) = ARGUMENTS
        .iter()
        .filter(matches)
        .max_by_key(|(entry, _)| entry.len())
    else {
        return false;
    };
    match kind {
        Allow | AllowPrefix => true,
        Deny | DenyPrefix => false,
        IncludeDir => {
            !value.is_some_and(|dir| Path::new(dir).extension() == Some(OsStr::new("hmap")))
        }
        Language => value
            .and_then(OsStr::to_str)
            .is_some_and(|language| LANGUAGES.contains(&language)),
    }
}

/// The time macros. Their value comes from the clock, so a stored result cannot be right.
const TIME_MACROS: [&[u8]; 3] = [b"__TIME__", b"__DATE__", b"__TIMESTAMP__"];

/// Whether an argument holds `__TIME__`, `__DATE__` or `__TIMESTAMP__` (`-DSTAMP=__TIME__`).
/// The scan of the source cannot see these.
pub fn holds_time_macro<'a>(args: impl IntoIterator<Item = &'a OsStr>) -> bool {
    args.into_iter().any(|arg| {
        let bytes = arg.as_encoded_bytes();
        TIME_MACROS
            .iter()
            .any(|name| memchr::memmem::find(bytes, name).is_some())
    })
}

/// The rule for an argument that holds `__has_embed` or `__has_include`
/// (`-DHAS_A=__has_include(<a.h>)`): the scan of the source sees only the name of the macro,
/// not what it probes. `__has_include` also matches `__has_include_next`. A part of a probe name
/// in an argument (`-DPFX=__has_`) is for [`name_parts_make_a_probe`], see
/// [`name_parts_of_arguments`].
pub fn probe_in_arguments<'a>(args: impl IntoIterator<Item = &'a OsStr>) -> Option<&'static str> {
    let mut rule = None;
    for arg in args {
        let bytes = arg.as_encoded_bytes();
        if memchr::memmem::find(bytes, b"__has_embed").is_some() {
            return Some(EMBED);
        }
        if memchr::memmem::find(bytes, b"__has_include").is_some() {
            rule = Some(PROBE);
        }
    }
    rule
}

/// The names of the probes, also the names that old GCC versions use inside.
const PROBE_NAMES: [&[u8]; 5] = [
    b"__has_include",
    b"__has_include_next",
    b"__has_include__",
    b"__has_include_next__",
    b"__has_embed",
];

/// An identifier that is a part of a probe name, but not a whole one (`_`, `__has_`, `include`,
/// `_next`). Token pasting (`##`) makes a probe name only from such parts.
fn is_probe_name_part(name: &[u8]) -> bool {
    !name.is_empty()
        && !PROBE_NAMES.contains(&name)
        && PROBE_NAMES
            .iter()
            .any(|full| memchr::memmem::find(full, name).is_some())
}

/// An identifier that is a part of the name of one of `aliases`, but not a whole one: token
/// pasting can make the alias name from such parts, as a probe name (see [`is_probe_name_part`]).
fn is_alias_name_part(aliases: &[Alias], name: &[u8]) -> bool {
    !name.is_empty()
        && (aliases.iter()).any(|alias| {
            alias.name != name && alias.name.windows(name.len()).any(|part| part == name)
        })
}

/// The parts of probe names ([`is_probe_name_part`]) and of the names of `aliases` in the values
/// of the arguments: the identifiers after the first `=` (`-DPFX=__has_`).
pub fn name_parts_of_arguments<'a>(
    args: impl IntoIterator<Item = &'a OsStr>,
    aliases: &[Alias],
) -> Vec<Vec<u8>> {
    let mut parts = vec![];
    for arg in args {
        let bytes = arg.as_encoded_bytes();
        if let Some(equals) = memchr::memchr(b'=', bytes) {
            let names = bytes[equals + 1..].split(|b| !is_identifier_byte(*b));
            parts.extend(
                names
                    .filter(|n| is_probe_name_part(n) || is_alias_name_part(aliases, n))
                    .map(<[u8]>::to_vec),
            );
        }
    }
    parts
}

/// Whether an argument holds the name of one of `aliases` (`-DHAS2=HAS`): the scan of the text
/// cannot see that a macro of the command line is another alias.
pub fn alias_in_arguments<'a>(
    args: impl IntoIterator<Item = &'a OsStr>,
    aliases: &[Alias],
) -> bool {
    args.into_iter().any(|arg| {
        let bytes = arg.as_encoded_bytes();
        (aliases.iter()).any(|alias| memchr::memmem::find(bytes, &alias.name).is_some())
    })
}

/// Whether token pasting can make a probe name from `parts`: the parts of probe names that the
/// compile can paste (see [`TextScan::name_parts`] and [`name_parts_of_arguments`]), plus `_`,
/// which a predefined macro gives (`__USER_LABEL_PREFIX__` on Apple systems). A paste is two
/// parts or more, and each part of the result is a token of the text, of an argument, or of
/// a predefined macro, so a probe name that these parts cannot make in two parts or more cannot
/// come from a paste. The scan cannot read such a probe, so it refuses direct mode (rule
/// `probe`). The names of `aliases` count as probe names.
pub fn name_parts_make_a_probe<'a>(
    parts: impl IntoIterator<Item = &'a [u8]>,
    aliases: &[Alias],
) -> bool {
    let mut known: Vec<&[u8]> = parts.into_iter().collect();
    known.push(b"_");
    let names = PROBE_NAMES.iter().copied();
    names
        .chain(aliases.iter().map(|alias| alias.name.as_slice()))
        .any(|name| {
            // reach[i]: the first i bytes of the name are parts in a row.
            let mut reach = vec![false; name.len() + 1];
            reach[0] = true;
            for i in 0..name.len() {
                if !reach[i] {
                    continue;
                }
                for part in &known {
                    if name[i..].starts_with(part) && !(i == 0 && part.len() == name.len()) {
                        reach[i + part.len()] = true;
                    }
                }
            }
            reach[name.len()]
        })
}

/// Whether an `-include F` in `preprocessor_args` has `F.pch` or `F.gch` next to it. GCC and
/// Clang may read such a file in place of `F`, and no line marker names it. The arguments are
/// in the form that sccache keeps: `-include` and its value are two items.
pub fn has_implicit_pch(preprocessor_args: &[impl AsRef<OsStr>], cwd: &Path) -> bool {
    let mut args = preprocessor_args.iter().map(AsRef::as_ref);
    while let Some(arg) = args.next() {
        if arg != "-include" {
            continue;
        }
        let Some(file) = args.next() else {
            break;
        };
        let file = cwd.join(file);
        let beside = |extension: &str| {
            let mut name = file.clone().into_os_string();
            name.push(extension);
            Path::new(&name).exists()
        };
        if beside(".pch") || beside(".gch") {
            return true;
        }
    }
    false
}

/// Whether a `__has_include` probe is `__has_include` or `__has_include_next`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProbeKind {
    Include,
    IncludeNext,
}

/// Whether the name of a probe is written `"name"` or `<name>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeForm {
    Quoted,
    Angle,
}

/// A `__has_include` or `__has_include_next` probe with a literal name. The preprocessed text
/// has no trace of a probe, so the entry must record each one and a hit must check it again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Probe {
    pub kind: ProbeKind,
    pub form: ProbeForm,
    pub name: Vec<u8>,
}

/// An alias of a probe name: an object-like macro whose whole body is `__has_include` or
/// `__has_include_next` (googletest: `#define GTEST_INTERNAL_HAS_INCLUDE __has_include`). A use
/// of the alias name is a use of the probe name, so the scan of each file of a compile that has
/// an alias reads its uses like probes (see [`scan_text_with_aliases`]). The name counts as an
/// alias wherever it is defined so, whatever else defines or undefines it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Alias {
    pub name: Vec<u8>,
    pub kind: ProbeKind,
}

/// All `aliases` of a compile, sorted, each once. `None` when one name is an alias of both
/// `__has_include` and `__has_include_next`: its uses have no one kind.
pub fn merge_aliases<'a>(aliases: impl IntoIterator<Item = &'a Alias>) -> Option<Vec<Alias>> {
    let mut all: Vec<Alias> = aliases.into_iter().cloned().collect();
    all.sort_unstable();
    all.dedup();
    let twice = all.windows(2).any(|pair| pair[0].name == pair[1].name);
    (!twice).then_some(all)
}

/// An angle probe `__has_include(<name>)` in the body of a `#define`. Where the macro is used,
/// the preprocessor expands the macros in the name (`<FOO/y.h>` with `#define FOO bar` asks for
/// `bar/y.h`), but the folder of the file that uses it does not count (an angle probe does not
/// search it). So the probe is recorded like one on an `#if` line only when no identifier of
/// its name can be a macro of the compile (see `shadows_of` in c.rs); else the rule is `probe`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MacroProbe {
    pub probe: Probe,
    /// The identifiers in the name (`tbb`, `tbb`, `h` of `tbb/tbb.h`).
    pub identifiers: Vec<Vec<u8>>,
}

/// An `#include`, `#include_next` or `#import` with a literal name. An include that a guard
/// skips leaves no line marker, so the shadow check reads its name here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncludeDirective {
    /// `#include_next`, which starts after the folder of the file that holds it.
    pub next: bool,
    pub form: ProbeForm,
    pub name: Vec<u8>,
}

/// What the scan of the text of one file (the source or an include) found. See [`scan_text`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextScan {
    /// `__TIME__`, `__DATE__` or `__TIMESTAMP__` anywhere in the text, comments too.
    pub time_macro: bool,
    /// An `#embed` directive, or `__has_embed` on a directive line.
    pub embed: bool,
    /// A probe whose name is not a literal `"name"` or `<name>` (a macro makes it).
    pub non_literal_probe: bool,
    /// The probes with a literal name, in the order of the text.
    pub probes: Vec<Probe>,
    /// The includes with a literal name, in the order of the text, also those in a branch
    /// that the preprocessor skips. An include whose name a macro makes is not here.
    pub includes: Vec<IncludeDirective>,
    /// The parts of probe names (`__has_`, `include`) that token pasting can use: identifiers
    /// on `#if` and `#elif` lines and in the bodies of `#define` (not the macro names, the
    /// parameters and the operands of `defined`), sorted, each once. See
    /// [`name_parts_make_a_probe`]: a compile checks the parts of all its files together.
    pub name_parts: Vec<Vec<u8>>,
    /// The angle probes in the bodies of `#define`, in the order of the text.
    pub macro_probes: Vec<MacroProbe>,
    /// The names of the macros that a `#define` of the text defines (also in a skipped
    /// branch), sorted, each once.
    pub defined: Vec<Vec<u8>>,
    /// The aliases of probe names that a `#define` of the text defines (also in a skipped
    /// branch), sorted, each once.
    pub aliases: Vec<Alias>,
}

impl TextScan {
    /// The rule that refuses direct mode for a compile that reads this file. `time_macros` is
    /// false only when the configuration ignores the time macros.
    pub fn refusal(&self, time_macros: bool) -> Option<&'static str> {
        if time_macros && self.time_macro {
            Some(TIME_MACRO)
        } else if self.embed {
            Some(EMBED)
        } else if self.non_literal_probe {
            Some(PROBE)
        } else {
            None
        }
    }
}

/// Scan the text of a source or an include for what the preprocessed text does not show: a
/// time macro (anywhere), `#embed` and `__has_embed` (the embedded file is in no line marker),
/// and `__has_include` and `__has_include_next` probes (a probe leaves no line marker).
///
/// Only directive lines count for `#embed`, `__has_embed` and the probes: a comment that talks
/// about `#embed` keeps direct mode. A directive line is a logical line (lines joined over a
/// backslash and a newline) whose first token is `#` (or `%:` or `??=`), after blanks and
/// block comments. Comments and string literals inside a directive are skipped. The name of a
/// `#define` or `#undef` is not a probe (`#define __has_include(x) 0`), and neither is the name
/// with no `(` after it (`#ifdef __has_include`, `defined(__has_include)`).
///
/// An alias definition (`#define HAS __has_include`, see [`Alias`]) goes to
/// [`TextScan::aliases`] and is no probe. Its uses are probes only for
/// [`scan_text_with_aliases`], which gets the aliases of all files of the compile.
///
/// A case that the scan cannot read for sure counts as found, so that the compile goes to the
/// preprocessor.
pub fn scan_text(text: &[u8]) -> TextScan {
    scan_text_with_aliases(text, &[])
}

/// [`scan_text`], where each name of `aliases` is read as its probe name: `HAS(<a.h>)` on an
/// `#if` or `#elif` line is a probe of `<a.h>`, in a `#define` body it is a probe of a macro body
/// (see [`MacroProbe`]), and any other use is a non-literal probe (rule `probe`), also an alias
/// of an alias (`#define HAS2 HAS`). A part of an alias name counts for token pasting as a part
/// of a probe name.
pub fn scan_text_with_aliases(text: &[u8], aliases: &[Alias]) -> TextScan {
    let text = splice_lines(text);
    let text: &[u8] = &text;
    let mut scan = TextScan {
        time_macro: TIME_MACROS
            .iter()
            .any(|name| memchr::memmem::find(text, name).is_some()),
        ..TextScan::default()
    };
    let mut start = if text.starts_with(UTF8_BOM) {
        UTF8_BOM.len()
    } else {
        0
    };
    while start < text.len() {
        let end = memchr::memchr(b'\n', &text[start..]).map_or(text.len(), |n| start + n);
        let line = &text[start..end];
        if memchr::memchr3(b'#', b'%', b'?', line).is_some()
            && let Some(after_hash) = directive_start(line)
        {
            directive(&text[start + after_hash..], &mut scan, aliases);
        }
        start = end + 1;
    }
    scan.name_parts.sort_unstable();
    scan.name_parts.dedup();
    scan.defined.sort_unstable();
    scan.defined.dedup();
    scan.aliases.sort_unstable();
    scan.aliases.dedup();
    scan
}

/// An include directive that the preprocessor wrote with `-dI`: a line `#include "a.h"`,
/// `#include_next <w.h>`, `#import "g.h"` or `#__include_macros "f.h"` (Clang adds a comment
/// after the name). The name is the one after macro expansion. `#__include_macros` is Clang's
/// form of `-imacros`.
pub fn include_echo(line: &[u8]) -> Option<IncludeDirective> {
    let rest = line.strip_prefix(b"#")?;
    let names: [(&[u8], bool); 4] = [
        (b"include_next", true),
        (b"include", false),
        (b"import", false),
        (b"__include_macros", false),
    ];
    let (next, rest) = names
        .iter()
        .find_map(|(name, next)| Some((*next, rest.strip_prefix(*name)?)))?;
    if !rest.first().copied().is_some_and(is_blank) {
        return None;
    }
    let (form, name) = literal_name(rest, 0)?;
    Some(IncludeDirective { next, form, name })
}

/// The `.incbin` and `.include` rule, on the preprocessed text (so a macro operand is already
/// expanded). The assembler reads the named file, and no line marker names it.
///
/// `.incbin` followed by anything but `(` (after blanks) is found, as in ccache's
/// `check_for_incbin_directive`: a tab, two blanks or an escaped quote in an inline `asm`
/// string count. `.include` followed (after blanks) by `"` or a backslash is found:
/// `.include "x.s"`, and `.include \"x.s\"` or `.include\t\"x.s\"` in an inline `asm` string.
/// A field named `include` (`cfg.include = 1`) is not.
pub fn assembler_reads_file(text: &[u8]) -> bool {
    let after = |at: usize| {
        let rest = &text[at..];
        let blanks = rest
            .iter()
            .take_while(|b| matches!(b, b' ' | b'\t'))
            .count();
        rest.get(blanks).copied()
    };
    let incbin = memchr::memmem::find_iter(text, b".incbin")
        .any(|at| after(at + b".incbin".len()) != Some(b'('));
    incbin
        || memchr::memmem::find_iter(text, b".include")
            .any(|at| matches!(after(at + b".include".len()), Some(b'"' | b'\\')))
}

const UTF8_BOM: &[u8] = b"\xef\xbb\xbf";

/// Bytes between tokens on one line.
fn is_blank(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\x0b' | b'\x0c')
}

/// A byte of an identifier (or of a number): letters, digits, `_`, `$` and any byte of a
/// UTF-8 sequence.
fn is_identifier_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'$' || byte >= 0x80
}

/// The text with each backslash-newline removed (also `??/`, and blanks between the backslash
/// and the newline, which GCC and Clang accept), as the preprocessor joins lines before it
/// reads directives. Borrowed when there is nothing to join.
fn splice_lines(text: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    let mut joined = Vec::new();
    let mut copied = 0;
    for newline in memchr::memchr_iter(b'\n', text) {
        let mut end = newline;
        while end > copied && is_blank(text[end - 1]) {
            end -= 1;
        }
        let backslash = if end > copied && text[end - 1] == b'\\' {
            end - 1
        } else if end >= copied + 3 && &text[end - 3..end] == b"??/" {
            end - 3
        } else {
            continue;
        };
        joined.extend_from_slice(&text[copied..backslash]);
        copied = newline + 1;
    }
    if copied == 0 {
        return std::borrow::Cow::Borrowed(text);
    }
    joined.extend_from_slice(&text[copied..]);
    std::borrow::Cow::Owned(joined)
}

/// Skip blanks and block comments from `at`. A block comment may go over lines. `None` if a
/// block comment does not end.
fn skip_blanks(text: &[u8], mut at: usize) -> Option<usize> {
    loop {
        while text.get(at).copied().is_some_and(is_blank) {
            at += 1;
        }
        if !text.get(at..)?.starts_with(b"/*") {
            return Some(at);
        }
        at += 2 + memchr::memmem::find(&text[at + 2..], b"*/")? + 2;
    }
}

/// Where the directive of `line` starts, after its `#` (or `%:` or `??=`): the first token of
/// the line, after blanks and block comments. A line that starts inside a block comment has its
/// first token after the end of that comment, so each `*/` of the line starts a candidate too.
fn directive_start(line: &[u8]) -> Option<usize> {
    let comment_ends = memchr::memmem::find_iter(line, b"*/").map(|at| at + 2);
    for start in std::iter::once(0).chain(comment_ends) {
        let Some(at) = skip_blanks(line, start) else {
            continue;
        };
        for hash in [&b"#"[..], b"%:", b"??="] {
            if line[at..].starts_with(hash) {
                return Some(at + hash.len());
            }
        }
    }
    None
}

/// The kind of a directive, for the probe rules.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DirectiveKind {
    /// `#define`: a probe in its body is answered where the macro is used.
    Define,
    /// `#if` and `#elif`: the probes of the line are answered here.
    Condition,
    /// Any other directive.
    Other,
}

/// Read one directive: `text` starts after its `#` and goes to the end of the file. The
/// directive ends at the first newline that is not in a block comment.
///
/// The probe rules: a `__has_include` or `__has_include_next` with a literal name on an `#if`
/// or `#elif` line is recorded, unless it is in the arguments of a macro call: there the
/// preprocessor expands the macros of its name first (`ID(__has_include(<version>))` with
/// `#define version nosuch.h` asks for `nosuch.h`), so it is read like a probe in a `#define`
/// body (see [`macro_probe`]). A `(` after a name, or after the `)` of a call (whose expansion
/// can end in the name of a macro: `F()(...)`, `CAT(I,D)(...)`), opens a call. A line with a
/// `)` that closes no `(` of it closes a call that a
/// macro opened, so its probes are non-literal. An object-like `#define` whose whole body is the name is an
/// alias ([`TextScan::aliases`]). These make the probe non-literal (rule `probe`): any other
/// argument; on an `#if` or `#elif` line, the name with no `(` after it (an argument of a
/// macro, `CAT(__has_include, _next)`); the name in any other `#define` body (see
/// [`macro_probe`]). A name of `aliases` is read as its probe name, but the body of an alias
/// definition that is such a name (an alias of an alias) is non-literal. On an `#if`, `#elif`
/// or `#define` line, an identifier that is a part of a probe name or of an alias name goes to
/// [`TextScan::name_parts`], for token pasting. The name of a macro (after `#define`, `#undef`,
/// `#ifdef`, `#ifndef`, `#elifdef`, `#elifndef`), the parameters of a `#define` and the operand
/// of `defined` are not uses.
fn directive(text: &[u8], scan: &mut TextScan, aliases: &[Alias]) {
    let mut at = 0;
    // The next identifier is the directive name.
    let mut first = true;
    let mut kind = DirectiveKind::Other;
    // The next identifier is the name of a macro (after `#define`, `#undef`, `#ifdef` ...).
    let mut macro_name = false;
    // The next identifier is the operand of `defined`.
    let mut defined_operand = false;
    // The parameters of the macro of a `#define`.
    let mut parameters: Vec<&[u8]> = vec![];
    // The name of the macro of a `#define`, and where the body of an object-like one starts.
    let mut defining: Option<&[u8]> = None;
    let mut body_from: Option<usize> = None;
    // On an `#if` or `#elif` line: for each open `(`, whether it opens the arguments of a call
    // of a macro (a name before it). A builtin such as `__has_feature(x)` counts too.
    let mut calls: Vec<bool> = vec![];
    // The last token is a name that can be a macro, or the `)` of a call whose expansion can
    // end in such a name: a `(` after it opens a call.
    let mut callee = false;
    // A `)` closes no `(` of the line: it closes a call that a macro opened (`#define OPEN
    // ID(`, then `#if OPEN __has_include(<version>))`), so the probes of the line can be in it.
    let mut closes_a_macro_call = false;
    let probes_before = scan.probes.len();
    while let Some(&byte) = text.get(at) {
        match byte {
            b'\n' => break,
            b'/' if text[at..].starts_with(b"//") => break,
            b'/' if text[at..].starts_with(b"/*") => {
                let Some(end) = memchr::memmem::find(&text[at + 2..], b"*/") else {
                    break;
                };
                at += 2 + end + 2;
            }
            b'"' | b'\'' => {
                first = false;
                macro_name = false;
                defined_operand = false;
                callee = false;
                at = after_quoted(text, at);
            }
            // A number, with its digit separators (`1'000`): a `'` in it starts no literal.
            _ if byte.is_ascii_digit() => {
                first = false;
                macro_name = false;
                defined_operand = false;
                callee = false;
                at += text[at..]
                    .iter()
                    .take_while(|b| is_identifier_byte(**b) || matches!(b, b'.' | b'\''))
                    .count();
            }
            _ if is_identifier_byte(byte) => {
                let start = at;
                let end = at
                    + text[at..]
                        .iter()
                        .take_while(|b| is_identifier_byte(**b))
                        .count();
                let name = &text[at..end];
                at = end;
                // Set again below for a name that can be a macro.
                callee = false;
                if first {
                    first = false;
                    scan.embed |= name == b"embed";
                    kind = match name {
                        b"define" => DirectiveKind::Define,
                        b"if" | b"elif" => DirectiveKind::Condition,
                        _ => DirectiveKind::Other,
                    };
                    macro_name = matches!(
                        name,
                        b"define" | b"undef" | b"ifdef" | b"ifndef" | b"elifdef" | b"elifndef"
                    );
                    let next = name == b"include_next";
                    if next || name == b"include" || name == b"import" {
                        if let Some((form, name)) = literal_name(text, at) {
                            scan.includes.push(IncludeDirective { next, form, name });
                        }
                        break;
                    }
                } else if macro_name {
                    macro_name = false;
                    if kind == DirectiveKind::Define {
                        scan.defined.push(name.to_vec());
                        defining = Some(name);
                    }
                    // The parameters of a function-like macro: `(` right after the name.
                    if kind == DirectiveKind::Define && text.get(at) == Some(&b'(') {
                        let end = at
                            + memchr::memchr2(b')', b'\n', &text[at..]).unwrap_or(text.len() - at);
                        parameters = (text[at + 1..end].split(|b| !is_identifier_byte(*b)))
                            .filter(|n| !n.is_empty())
                            .collect();
                        at = end;
                    } else if kind == DirectiveKind::Define {
                        body_from = Some(at);
                    }
                } else if defined_operand {
                    defined_operand = false;
                } else if name == b"defined" && kind == DirectiveKind::Condition {
                    defined_operand = true;
                } else if name == b"__has_embed" {
                    scan.embed = true;
                } else if let Some((probe_kind, of_alias)) = (probe_kind(name).map(|k| (k, false)))
                    .or_else(|| alias_kind(aliases, name).map(|k| (k, true)))
                {
                    // `#define HAS __has_include`: the whole body of an object-like macro.
                    let alias_definition = kind == DirectiveKind::Define
                        && body_from.is_some_and(|from| skip_blanks(text, from) == Some(start))
                        && rest_is_blank(text, at);
                    match kind {
                        DirectiveKind::Define if alias_definition => {
                            if of_alias {
                                scan.non_literal_probe = true;
                            } else if let Some(alias) = defining {
                                scan.aliases.push(Alias {
                                    name: alias.to_vec(),
                                    kind: probe_kind,
                                });
                            }
                        }
                        DirectiveKind::Define => {
                            at = macro_probe(text, at, probe_kind, &parameters, scan);
                        }
                        DirectiveKind::Condition if calls.contains(&true) => {
                            let after = macro_probe(text, at, probe_kind, &[], scan);
                            // Past the `(` of the probe: its `)` closes no call.
                            if after > at {
                                calls.push(false);
                            }
                            at = after;
                        }
                        DirectiveKind::Condition => {
                            at = probe(text, at, probe_kind, true, scan);
                        }
                        DirectiveKind::Other => at = probe(text, at, probe_kind, false, scan),
                    }
                } else {
                    callee = kind == DirectiveKind::Condition;
                    if kind != DirectiveKind::Other
                        && !parameters.contains(&name)
                        && (is_probe_name_part(name) || is_alias_name_part(aliases, name))
                    {
                        scan.name_parts.push(name.to_vec());
                    }
                }
            }
            _ => {
                if byte == b'(' {
                    calls.push(callee);
                } else if byte == b')' {
                    closes_a_macro_call |= calls.pop().is_none();
                }
                if !is_blank(byte) {
                    first = false;
                    macro_name = false;
                    // The expansion of a call can end in the name of a function-like macro,
                    // which takes the next `(` of the line (C11 6.10.3.4p1): `F()(...)` with
                    // `#define F() ID`, `CAT(I,D)(...)`. No operator of a constant expression
                    // puts a `(` right after a `)`, so such a `(` opens a call.
                    callee = byte == b')' && kind == DirectiveKind::Condition;
                    // `defined(X)`: the `(` comes before the operand.
                    defined_operand &= byte == b'(';
                }
                at += 1;
            }
        }
    }
    if kind == DirectiveKind::Condition && closes_a_macro_call && scan.probes.len() > probes_before
    {
        scan.non_literal_probe = true;
    }
}

/// Read the argument of a probe in the body of a `#define` whose name ends at `at`. A literal
/// `(<name>)` of `__has_include` whose name has no parameter of the macro, no `#` (stringize
/// or paste), no blank, no quote and no backslash goes to [`TextScan::macro_probes`]. Any
/// other form makes the probe non-literal (rule `probe`): `__has_include_next` (its start
/// depends on the file that uses it), a quoted name (searched from the folder of the file that
/// uses it), no `(` (other than an alias definition, see [`Alias`]), or a name that a macro
/// makes. Returns where the directive goes on: after the `(`, so that the identifiers of the
/// name also count for token pasting.
fn macro_probe(
    text: &[u8],
    at: usize,
    kind: ProbeKind,
    parameters: &[&[u8]],
    scan: &mut TextScan,
) -> usize {
    let Some(open) = skip_blanks(text, at).filter(|&i| text.get(i) == Some(&b'(')) else {
        scan.non_literal_probe = true;
        return at;
    };
    let start = skip_blanks(text, open + 1).filter(|&i| text.get(i) == Some(&b'<'));
    let name_end = start.and_then(|start| {
        let name_start = start + 1;
        memchr::memchr2(b'>', b'\n', &text[name_start..])
            .map(|n| name_start + n)
            .filter(|&end| text[end] == b'>' && end > name_start)
    });
    let paren =
        name_end.and_then(|end| skip_blanks(text, end + 1).filter(|&i| text.get(i) == Some(&b')')));
    let (Some(start), Some(name_end), Some(_)) = (start, name_end, paren) else {
        scan.non_literal_probe = true;
        return open + 1;
    };
    let name = &text[start + 1..name_end];
    let plain = !name
        .iter()
        .any(|&b| is_blank(b) || matches!(b, b'#' | b'"' | b'\'' | b'\\'))
        && memchr::memmem::find(name, b"/*").is_none()
        && memchr::memmem::find(name, b"//").is_none();
    let identifiers: Vec<Vec<u8>> = (name.split(|b| !is_identifier_byte(*b)))
        .filter(|n| !n.is_empty())
        .map(<[u8]>::to_vec)
        .collect();
    let parameter = (identifiers.iter()).any(|n| parameters.contains(&n.as_slice()));
    if kind != ProbeKind::Include || !plain || parameter {
        scan.non_literal_probe = true;
        return open + 1;
    }
    scan.macro_probes.push(MacroProbe {
        probe: Probe {
            kind,
            form: ProbeForm::Angle,
            name: name.to_vec(),
        },
        identifiers,
    });
    open + 1
}

/// The names of the macros that `-D` and `-U` arguments in `args` define or undefine (`-DX`,
/// `-DX=1`, `-D X`, `-DF(a)=a`, `-UX`, `-U X`).
pub fn define_names<'a>(args: impl IntoIterator<Item = &'a OsStr>) -> Vec<Vec<u8>> {
    let mut names = vec![];
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let bytes = arg.as_encoded_bytes();
        let body = match bytes {
            b"-D" | b"-U" => match args.next() {
                Some(next) => next.as_encoded_bytes(),
                None => break,
            },
            _ => match bytes
                .strip_prefix(b"-D")
                .or_else(|| bytes.strip_prefix(b"-U"))
            {
                Some(body) => body,
                None => continue,
            },
        };
        let end = body
            .iter()
            .position(|b| matches!(b, b'=' | b'('))
            .unwrap_or(body.len());
        names.push(body[..end].to_vec());
    }
    names
}

/// The kind of the probe named `name`, if it is one (old GCC versions name them with `__` at
/// the end inside).
fn probe_kind(name: &[u8]) -> Option<ProbeKind> {
    match name {
        b"__has_include" | b"__has_include__" => Some(ProbeKind::Include),
        b"__has_include_next" | b"__has_include_next__" => Some(ProbeKind::IncludeNext),
        _ => None,
    }
}

/// The kind of the alias named `name` in `aliases`, if it is one.
fn alias_kind(aliases: &[Alias], name: &[u8]) -> Option<ProbeKind> {
    (aliases.iter())
        .find(|alias| alias.name == name)
        .map(|alias| alias.kind)
}

/// Whether the directive has nothing but blanks and comments after `at`.
fn rest_is_blank(text: &[u8], at: usize) -> bool {
    skip_blanks(text, at)
        .is_some_and(|i| matches!(text.get(i), None | Some(b'\n')) || text[i..].starts_with(b"//"))
}

/// The literal name `"name"` or `<name>` after the name of an include directive that ends at
/// `at`, if it has one on its line.
fn literal_name(text: &[u8], at: usize) -> Option<(ProbeForm, Vec<u8>)> {
    let start = skip_blanks(text, at)?;
    let (form, close) = match text.get(start) {
        Some(b'"') => (ProbeForm::Quoted, b'"'),
        Some(b'<') => (ProbeForm::Angle, b'>'),
        _ => return None,
    };
    let name_start = start + 1;
    let end = name_start + memchr::memchr2(close, b'\n', &text[name_start..])?;
    (text[end] == close && end > name_start).then(|| (form, text[name_start..end].to_vec()))
}

/// The position after the string or character literal that starts at `at`, or the end of the
/// line if it does not end there.
fn after_quoted(text: &[u8], at: usize) -> usize {
    let quote = text[at];
    let mut i = at + 1;
    while let Some(&byte) = text.get(i) {
        match byte {
            b'\\' => i += 2,
            b'\n' => return i,
            _ if byte == quote => return i + 1,
            _ => i += 1,
        }
    }
    text.len()
}

/// Read the argument of a probe whose name ends at `at`: a literal `("name")` or `(<name>)` is
/// recorded, any other argument makes the probe non-literal. No `(` is a non-literal probe on
/// a `condition` line (`#if` or `#elif`), where the name can only be a probe or the argument
/// of a macro, and no probe on another line. Returns where the directive goes on.
fn probe(text: &[u8], at: usize, kind: ProbeKind, condition: bool, scan: &mut TextScan) -> usize {
    let Some(open) = skip_blanks(text, at).filter(|&i| text.get(i) == Some(&b'(')) else {
        scan.non_literal_probe |= condition;
        return at;
    };
    let Some(start) = skip_blanks(text, open + 1) else {
        scan.non_literal_probe = true;
        return open + 1;
    };
    let (form, close) = match text.get(start) {
        Some(b'"') => (ProbeForm::Quoted, b'"'),
        Some(b'<') => (ProbeForm::Angle, b'>'),
        _ => {
            scan.non_literal_probe = true;
            return start;
        }
    };
    let name_start = start + 1;
    let name_end = memchr::memchr2(close, b'\n', &text[name_start..])
        .map(|n| name_start + n)
        .filter(|&end| text[end] == close);
    let paren =
        name_end.and_then(|end| skip_blanks(text, end + 1).filter(|&i| text.get(i) == Some(&b')')));
    let (Some(name_end), Some(paren)) = (name_end, paren) else {
        scan.non_literal_probe = true;
        return name_start;
    };
    scan.probes.push(Probe {
        kind,
        form,
        name: text[name_start..name_end].to_vec(),
    });
    paren + 1
}

#[cfg(test)]
mod test {
    use super::*;
    use std::ffi::OsString;

    fn allowed(text: &str, value: Option<&str>) -> bool {
        argument_allowed(text.as_ref(), value.map(AsRef::as_ref))
    }

    #[test]
    fn the_table_is_sorted_and_has_each_text_once() {
        for pair in ARGUMENTS.windows(2) {
            assert!(pair[0].0 < pair[1].0, "{:?} before {:?}", pair[0], pair[1]);
        }
    }

    #[test]
    fn each_allowed_family_passes() {
        for (text, value) in [
            ("-c", None),
            ("-dynamic", None),
            ("-o", Some("x.o")),
            ("-I", Some("inc")),
            ("-iquote", Some("q")),
            ("-isystem", Some("/sys")),
            ("-idirafter", Some("after")),
            ("-D", Some("NDEBUG")),
            ("-U", Some("X")),
            ("-include", Some("cfg.h")),
            ("-imacros", Some("m.h")),
            ("-std", Some("c11")),
            ("-O2", None),
            ("-Os", None),
            ("-g", None),
            ("-gsplit-dwarf", None),
            ("-Wall", None),
            ("-Wextra", None),
            ("-Wpedantic", None),
            ("-Werror=pedantic", None),
            ("-w", None),
            ("-pedantic", None),
            ("-pedantic-errors", None),
            ("-m64", None),
            ("-mllvm", Some("-x")),
            ("-arch", Some("arm64")),
            ("-target", Some("x86_64-apple-macos")),
            ("--target", Some("x86_64-apple-macos")),
            ("--target=x86_64-apple-macos", None),
            ("-isysroot", Some("/sdk")),
            ("--sysroot", Some("/sdk")),
            ("-stdlib", Some("libc++")),
            ("-pthread", None),
            ("-pipe", None),
            ("-MD", None),
            ("-MMD", None),
            ("-MF", Some("x.d")),
            ("-MT", Some("x.o")),
            ("-MQ", Some("x.o")),
            ("-MP", None),
            ("-fPIC", None),
            ("-fcolor-diagnostics", None),
            ("-ffile-prefix-map=/a=.", None),
            ("-fdebug-compilation-dir", Some(".")),
        ] {
            assert!(allowed(text, value), "{text} {value:?} must be allowed");
        }
        for language in LANGUAGES {
            assert!(allowed("-x", Some(language)), "-x {language}");
        }
    }

    #[test]
    fn each_denied_form_is_refused() {
        for (text, value) in [
            ("-x", Some("c-header")),
            ("-x", Some("c++-header")),
            ("-x", Some("objective-c-header")),
            ("-x", Some("c++-module")),
            ("-x", Some("cuda")),
            ("-x", None),
            ("-emit-pch", None),
            ("-include-pch", Some("cfg.h.pch")),
            ("-fpch-instantiate-templates", None),
            ("-fpch-codegen", None),
            ("-fmodules", None),
            ("-fmodules-ts", None),
            ("-fmodules-cache-path=/m", None),
            ("-fmodule-file", Some("a.pcm")),
            ("-fmodule-map-file", Some("m.modulemap")),
            ("-fmodule-output", None),
            ("-fcxx-modules", None),
            ("-fimplicit-modules", None),
            ("-fprebuilt-module-path=/m", None),
            ("-fprebuilt-implicit-modules", None),
            ("-fbuiltin-module-map", None),
            ("-ivfsoverlay", Some("o.yaml")),
            ("--vfsoverlay", Some("o.yaml")),
            ("--embed-dir=/data", None),
            ("-iprefix", Some("/p")),
            ("-iwithprefix", Some("x")),
            ("-iwithprefixbefore", Some("x")),
            ("-iwithsysroot", Some("x")),
            ("-I", Some("App.hmap")),
            ("-iquote", Some("App-project.hmap")),
            ("-isystem", Some("x.hmap")),
            ("-idirafter", Some("x.hmap")),
            ("-F", Some("/Frameworks")),
            ("-iframework", Some("/Frameworks")),
            ("-Xpreprocessor", Some("-MD")),
            ("-Wp", Some("-MD")),
            ("-Wp,-MD,x.d", None),
            ("-MG", None),
            ("-H", None),
            ("-save-temps", None),
            ("-save-temps=obj", None),
            ("--save-temps", None),
            ("-Xclang", Some("-include-pch")),
            ("-Xclang", Some("-fno-pch-timestamp")),
            ("@args.rsp", None),
            ("-gcc-toolchain", Some("/gcc")),
            // Not on the list.
            ("-ansi", None),
            ("-dM", None),
            ("-dI", None),
            ("-dynamiclib", None),
            ("-nostdinc", None),
            ("-trigraphs", None),
            ("-dependency-file", Some("x.d")),
            ("--param", Some("x=1")),
        ] {
            assert!(!allowed(text, value), "{text} {value:?} must be refused");
        }
    }

    #[test]
    fn a_decision_only_goes_down() {
        let mut decision = Decision::allowed();
        assert!(decision.is_allowed());
        assert!(decision.refuse(FLAG));
        assert!(
            !decision.refuse(PATH_DEFINE),
            "only the first refusal counts"
        );
        assert_eq!(decision.rule(), Some(FLAG));
        assert!(!decision.is_allowed());
    }

    #[test]
    fn a_time_macro_in_an_argument_is_found() {
        for arg in ["-DSTAMP=__TIME__", "-DD=__DATE__", "-DT=__TIMESTAMP__"] {
            assert!(
                holds_time_macro([OsStr::new("-O2"), OsStr::new(arg)]),
                "{arg}"
            );
        }
        assert!(!holds_time_macro([
            OsStr::new("-DTIME=1"),
            OsStr::new("-D__TIME")
        ]));
    }

    #[test]
    fn a_pch_beside_an_include_is_found() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("cfg.h"), "").unwrap();
        let args = ["-Iinc", "-include", "cfg.h"];
        assert!(!has_implicit_pch(&args, dir.path()));
        for extension in [".pch", ".gch"] {
            let pch = dir.path().join(format!("cfg.h{extension}"));
            std::fs::write(&pch, "").unwrap();
            assert!(has_implicit_pch(&args, dir.path()), "{extension}");
            std::fs::remove_file(&pch).unwrap();
        }
        // GCC also takes a folder of PCH files.
        std::fs::create_dir(dir.path().join("cfg.h.gch")).unwrap();
        assert!(has_implicit_pch(&args, dir.path()));
        // Only the value of -include counts.
        assert!(!has_implicit_pch(&["-include"], dir.path()));
        assert!(!has_implicit_pch(&["-imacros", "cfg.h"], dir.path()));
    }

    #[test]
    fn a_probe_in_an_argument_is_found() {
        let rule = |args: &[&str]| probe_in_arguments(args.iter().map(OsStr::new));
        assert_eq!(rule(&["-DHAS_A=__has_include(<a.h>)"]), Some(PROBE));
        assert_eq!(rule(&["-DN=__has_include_next(<a.h>)"]), Some(PROBE));
        assert_eq!(rule(&["-DE=__has_embed(\"d.bin\")"]), Some(EMBED));
        assert_eq!(
            rule(&["-DA=__has_include(<a.h>)", "-DE=__has_embed(<d>)"]),
            Some(EMBED)
        );
        assert_eq!(rule(&["-DHAS_A=1", "-Iinclude"]), None);
    }

    #[test]
    fn the_include_directives_of_dash_d_i_are_read() {
        let read = |line: &str| {
            include_echo(line.as_bytes())
                .map(|d| (d.next, d.form, String::from_utf8(d.name).unwrap()))
        };
        use ProbeForm::*;
        let found = |next, form, name: &str| Some((next, form, name.to_owned()));
        assert_eq!(read("#include \"a.h\""), found(false, Quoted, "a.h"));
        assert_eq!(
            read("#include \"a.h\" /* clang -E -dI */"),
            found(false, Quoted, "a.h")
        );
        assert_eq!(read("#include <sys/b.h>"), found(false, Angle, "sys/b.h"));
        assert_eq!(read("#include_next <w.h>"), found(true, Angle, "w.h"));
        assert_eq!(read("#import \"g.h\""), found(false, Quoted, "g.h"));
        assert_eq!(
            read("#__include_macros \"f.h\""),
            found(false, Quoted, "f.h")
        );
        for line in [
            "# 1 \"a.h\" 1",
            "#includex \"a.h\"",
            "#include",
            "#pragma once",
            "x",
        ] {
            assert_eq!(read(line), None, "{line}");
        }
    }

    #[test]
    fn the_parts_of_probe_names_in_arguments_are_found() {
        let parts = |args: &[&str]| name_parts_of_arguments(args.iter().map(OsStr::new), &[]);
        assert_eq!(parts(&["-DPFX=__has_"]), [b"__has_".to_vec()]);
        assert_eq!(
            parts(&["-D", "P=x+include"]),
            [b"x".to_vec(), b"include".to_vec()]
        );
        for arg in [
            "-std=c11",
            "-D_GNU_SOURCE",
            "-D__has_=1",
            "-DX=__hasx",
            "-I_",
        ] {
            assert!(parts(&[arg]).is_empty(), "{arg}");
        }
    }

    #[test]
    fn pasted_probe_names_are_found_from_their_parts() {
        let makes =
            |parts: &[&str]| name_parts_make_a_probe(parts.iter().map(|p| p.as_bytes()), &[]);
        for parts in [
            &["__has_", "include"][..],
            &["_has_include"],
            &["__h", "as_", "include_", "next"],
            &["__has_e", "mbed"],
            &["__", "has", "_", "include"],
            &["__has_include_", "_"],
        ] {
            assert!(makes(parts), "{parts:?}");
        }
        for parts in [
            &[][..],
            &["__has_"],
            &["include", "next", "_next"],
            &["__has_inc", "lud"],
            &["__padding1_", "__LINE__"],
        ] {
            assert!(!makes(parts), "{parts:?}");
        }
        // The scan keeps the parts of the condition lines and of the macro bodies.
        let found = scan(
            "#define P(a, b) a##b\n#if P(__has_, include)(<a.h>)\n#define Q(e) e##_next x\n\
             #ifdef __has_\n#endif\n#if defined(_)\n#endif\n#error __has_ include\n",
        );
        let wanted: Vec<Vec<u8>> = (["__has_", "_next", "a", "h", "include", "x"].iter())
            .map(|p| p.as_bytes().to_vec())
            .collect();
        assert_eq!(found.name_parts, wanted);
        assert!(name_parts_make_a_probe(
            found.name_parts.iter().map(Vec::as_slice),
            &[]
        ));
        assert_eq!(found.refusal(true), None);
    }

    fn alias(name: &str, kind: ProbeKind) -> Alias {
        Alias {
            name: name.as_bytes().to_vec(),
            kind,
        }
    }

    /// An object-like `#define` whose whole body is a probe name is an alias, not a probe.
    #[test]
    fn an_alias_definition_is_recorded() {
        use ProbeKind::*;
        for (text, wanted) in [
            ("#define HAS __has_include\n", vec![alias("HAS", Include)]),
            (
                "#  define HAS_NEXT __has_include_next /* c */\n",
                vec![alias("HAS_NEXT", IncludeNext)],
            ),
            (
                "#define H /* c */ __has_include // c\n",
                vec![alias("H", Include)],
            ),
            ("#define OLD __has_include__\n", vec![alias("OLD", Include)]),
            (
                "#ifdef __has_include\n#define GT __has_include\n#else\n#define GT(...) 0\n#endif\n",
                vec![alias("GT", Include)],
            ),
            (
                "#define B __has_include\n#define A __has_include\n#define A __has_include\n",
                vec![alias("A", Include), alias("B", Include)],
            ),
        ] {
            let found = scan(text);
            assert_eq!(found.aliases, wanted, "{text:?}");
            assert!(!found.non_literal_probe, "{text:?}");
            assert!(found.probes.is_empty(), "{text:?}");
            assert_eq!(found.refusal(true), None, "{text:?}");
        }
        // With no aliases known, the use of one is no probe: the compile reads the file again
        // with the aliases of all its files (see `scan_text_with_aliases`).
        let found = scan("#define HAS __has_include\n#if HAS(<a.h>)\n#endif\n");
        assert!(found.probes.is_empty() && !found.non_literal_probe);
    }

    /// Other bodies with a probe name and no `(` are no alias: they stay non-literal.
    #[test]
    fn a_probe_name_in_another_body_is_no_alias() {
        for text in [
            "#define F() __has_include\n",
            "#define F(x) __has_include\n",
            "#define X (__has_include)\n",
            "#define X 1 __has_include\n",
            "#define X __has_include __has_include\n",
            "#define X __has_include ## _next\n",
        ] {
            let found = scan(text);
            assert!(found.aliases.is_empty(), "{text:?}: {:?}", found.aliases);
            assert!(found.non_literal_probe, "{text:?}");
        }
    }

    /// With the aliases of the compile, a literal call of an alias on an `#if` or `#elif` line
    /// is a probe of its kind, and an angle call in a macro body is a probe of a macro body.
    #[test]
    fn the_literal_uses_of_an_alias_are_probes() {
        use ProbeForm::*;
        use ProbeKind::*;
        let aliases = [alias("HAS", Include), alias("NXT", IncludeNext)];
        for (text, wanted) in [
            ("#if HAS(<a.h>)\n", vec![literal(Include, Angle, "a.h")]),
            (
                "#elif NXT( \"b.h\" )\n",
                vec![literal(IncludeNext, Quoted, "b.h")],
            ),
            (
                "#if defined(HAS) && HAS(<a.h>) || \\\n    HAS /**/ (<sys/b.h>)\n",
                vec![
                    literal(Include, Angle, "a.h"),
                    literal(Include, Angle, "sys/b.h"),
                ],
            ),
            (
                "#define HAS __has_include\n#if HAS(<a.h>)\n",
                vec![literal(Include, Angle, "a.h")],
            ),
            ("#ifdef HAS\n#undef HAS\n#if defined HAS\n", vec![]),
        ] {
            let found = scan_text_with_aliases(text.as_bytes(), &aliases);
            assert_eq!(found.probes, wanted, "{text:?}");
            assert!(!found.non_literal_probe, "{text:?}");
        }
        let found = scan_text_with_aliases(b"#define USE HAS(<t/t.h>)\n", &aliases);
        assert!(!found.non_literal_probe);
        let names: Vec<_> = (found.macro_probes.iter())
            .map(|m| m.probe.name.clone())
            .collect();
        assert_eq!(names, [b"t/t.h".to_vec()]);
    }

    /// On an `#if` or `#elif` line, the preprocessor expands the macros in the arguments of a
    /// macro call before it answers a probe there: `ID(__has_include(<version>))` with
    /// `#define version nosuch.h` asks for `nosuch.h` (Apple clang 21). So an angle probe in
    /// the arguments of a call is a probe of a macro body, and any other probe there is not
    /// literal. A `(` right after the `)` of a call opens a call too: the expansion can end in
    /// the name of a macro (`#define F() ID`, then `F()(...)`). A probe in parentheses with no
    /// name or `)` right before them is read as before.
    #[test]
    fn a_probe_in_the_arguments_of_a_macro_call_is_a_macro_probe() {
        use ProbeForm::*;
        use ProbeKind::*;
        let aliases = [alias("HAS", Include)];
        for text in [
            "#if ID(__has_include(<version>))\n",
            "#if ID (1, __has_include( <version> ))\n",
            "#elif A(B(0), (__has_include(<version>)))\n",
            "#if ID(HAS(<version>))\n",
            "#if ID /* c */ (HAS(<version>))\n",
            // The expansion of `F()` or `CAT(I,D)` can be the name of a macro: the next `(`
            // opens its call.
            "#if F()(__has_include(<version>))\n",
            "#if F() /* c */ (HAS(<version>))\n",
            "#if CAT(I,D)(HAS(<version>))\n",
            "#elif 1 && G(0)(1)(__has_include(<version>))\n",
        ] {
            let found = scan_text_with_aliases(text.as_bytes(), &aliases);
            assert!(found.probes.is_empty(), "{text:?}");
            assert!(!found.non_literal_probe, "{text:?}");
            let names: Vec<_> = (found.macro_probes.iter())
                .map(|m| m.probe.name.clone())
                .collect();
            assert_eq!(names, [b"version".to_vec()], "{text:?}");
        }
        for text in [
            "#if ID(__has_include(\"v.h\"))\n",
            "#if ID(__has_include_next(<v.h>))\n",
            "#if ID(HAS(\"v.h\"))\n",
            "#if F()(__has_include(\"v.h\"))\n",
            "#if CAT(I,D)(HAS(\"v.h\"))\n",
        ] {
            let found = scan_text_with_aliases(text.as_bytes(), &aliases);
            assert!(found.non_literal_probe, "{text:?}");
        }
        for text in [
            "#if (__has_include(<a.h>))\n",
            "#if defined(X) && __has_include(<a.h>)\n",
            "#if defined (X) && (__has_include(<a.h>))\n",
            "#if ID(1) && __has_include(<a.h>)\n",
            "#if ID(1) && (HAS(<a.h>))\n",
            "#if (1) && (__has_include(<a.h>))\n",
            "#if defined(X) || (__has_include(<a.h>))\n",
        ] {
            let found = scan_text_with_aliases(text.as_bytes(), &aliases);
            assert_eq!(found.probes, [literal(Include, Angle, "a.h")], "{text:?}");
            assert!(found.macro_probes.is_empty(), "{text:?}");
            assert!(!found.non_literal_probe, "{text:?}");
        }
    }

    /// A `)` on an `#if` or `#elif` line that closes no `(` of the line closes a call that a
    /// macro opened (`#define OPEN ID(`, then `#if OPEN __has_include(<version>))`): a probe
    /// on such a line is not literal.
    #[test]
    fn a_probe_on_a_line_that_closes_a_call_of_a_macro_is_not_literal() {
        let aliases = [alias("HAS", ProbeKind::Include)];
        for text in [
            "#if OPEN __has_include(<version>))\n",
            "#if OPEN HAS(<version>))\n",
            "#if OPEN 1) && __has_include(<a.h>)\n",
        ] {
            let found = scan_text_with_aliases(text.as_bytes(), &aliases);
            assert!(found.non_literal_probe, "{text:?}");
        }
        let found = scan_text(b"#if OPEN 1)\n#if __has_include(<a.h>)\n");
        assert!(!found.non_literal_probe);
        assert_eq!(found.probes.len(), 1);
    }

    /// Every other use of an alias is a non-literal probe.
    #[test]
    fn another_use_of_an_alias_is_not_literal() {
        use ProbeKind::*;
        let aliases = [alias("HAS", Include), alias("NXT", IncludeNext)];
        for text in [
            "#if HAS(HDR)\n",
            "#if HAS\n",
            "#if F(HAS)\n",
            "#if HAS(<a.h>) && HAS(B)\n",
            "#define HAS2 HAS\n",
            "#define HAS_H(h) HAS(h)\n",
            "#define HAS_Q HAS(\"a.h\")\n",
            "#define NXT_A NXT(<a.h>)\n",
            "#define CALL(m) m(<a.h>)\n#if CALL(HAS)\n",
        ] {
            let found = scan_text_with_aliases(text.as_bytes(), &aliases);
            assert!(found.non_literal_probe, "{text:?}");
            assert_eq!(found.refusal(true), Some(PROBE), "{text:?}");
        }
    }

    /// The parts of an alias name count for token pasting, in the text and in the arguments.
    #[test]
    fn the_parts_of_alias_names_are_found() {
        let aliases = [alias("HAS_INC", ProbeKind::Include)];
        let found = scan_text_with_aliases(
            b"#define CAT(a, b) a##b\n#if CAT(HAS_, INC)(<a.h>)\n",
            &aliases,
        );
        assert!(!found.non_literal_probe);
        assert!(found.name_parts.contains(&b"HAS_".to_vec()));
        assert!(found.name_parts.contains(&b"INC".to_vec()));
        let parts = found.name_parts.iter().map(Vec::as_slice);
        assert!(name_parts_make_a_probe(parts, &aliases));
        assert!(!name_parts_make_a_probe([&b"HAS_"[..]], &aliases));
        assert!(!name_parts_make_a_probe([&b"HAS_"[..], b"INC"], &[]));
        let args = [OsStr::new("-DP=HAS_"), OsStr::new("-DQ=INC")];
        assert_eq!(
            name_parts_of_arguments(args, &aliases),
            [b"HAS_".to_vec(), b"INC".to_vec()]
        );
        assert!(name_parts_of_arguments(args, &[]).is_empty());
    }

    #[test]
    fn the_aliases_of_a_compile_are_merged() {
        use ProbeKind::*;
        let (a, b) = (alias("A", Include), alias("B", IncludeNext));
        assert_eq!(
            merge_aliases([&b, &a, &b]),
            Some(vec![a.clone(), b.clone()])
        );
        assert_eq!(merge_aliases([&a, &alias("A", IncludeNext)]), None);
        assert_eq!(merge_aliases([]), Some(vec![]));
        let aliases = [a];
        assert!(alias_in_arguments([OsStr::new("-DHAS2=A")], &aliases));
        assert!(!alias_in_arguments(
            [OsStr::new("-Iinc"), OsStr::new("-c")],
            &aliases
        ));
    }

    #[test]
    fn the_includes_with_a_literal_name_are_read() {
        let text = "#include \"a.h\"\n  #  include <sys/b.h> // c\n#include_next <c.h>\n\
                    #import \"d.h\"\n#include MACRO\n#if 0\n#include \"e.h\"\n#endif\n\
                    // #include \"f.h\"\n#define X \"#include <g.h>\"\n#include <>\n";
        let found: Vec<_> = (scan(text).includes.into_iter())
            .map(|d| (d.next, d.form, String::from_utf8(d.name).unwrap()))
            .collect();
        let wanted = [
            (false, ProbeForm::Quoted, "a.h"),
            (false, ProbeForm::Angle, "sys/b.h"),
            (true, ProbeForm::Angle, "c.h"),
            (false, ProbeForm::Quoted, "d.h"),
            (false, ProbeForm::Quoted, "e.h"),
        ];
        let wanted: Vec<_> = (wanted.into_iter())
            .map(|(next, form, name)| (next, form, name.to_owned()))
            .collect();
        assert_eq!(found, wanted);
    }

    fn scan(text: &str) -> TextScan {
        scan_text(text.as_bytes())
    }

    fn literal(kind: ProbeKind, form: ProbeForm, name: &str) -> Probe {
        Probe {
            kind,
            form,
            name: name.as_bytes().to_vec(),
        }
    }

    #[test]
    fn an_embed_directive_is_found() {
        for text in [
            "#embed \"d.bin\"\n",
            "#  embed <d.bin>\n",
            "  #embed \"d.bin\"\n",
            "# /*c*/ embed \"d.bin\"\n",
            "#embed\n",
            "int x;\n#embed \"d.bin\" limit(4)\n",
            "%:embed \"d.bin\"\n",
            "??=embed \"d.bin\"\n",
            "/* c */ #embed \"d.bin\"\n",
            "/* a comment\n   over lines */ #embed \"d.bin\"\n",
            "#em\\\nbed \"d.bin\"\n",
            "#\\\n embed \"d.bin\"\n",
            "#em\\  \r\nbed \"d.bin\"\n",
            "\u{feff}#embed \"d.bin\"\n",
            "#if __has_embed(\"d.bin\")\n#endif\n",
            "#elif __has_embed(<d.bin>) == 1\n",
            "#if V >= 1'000 && __has_embed(\"d.bin\")\n",
            "#if V >= 0x1'0p+1 && __has_embed(\"d.bin\")\n",
        ] {
            let found = scan(text);
            assert!(found.embed, "{text:?} has a live #embed");
            assert_eq!(found.refusal(true), Some(EMBED), "{text:?}");
        }
    }

    #[test]
    fn a_text_about_embed_is_not_found() {
        for text in [
            "/// Stores data related to a single #embed directive.\n",
            "// #embed \"d.bin\"\n",
            "x = \"#embed\";\n",
            "const char *s = \"#embed <d.bin>\";\n",
            "#embedded \"d.bin\"\n",
            "#define EMBED 1\n",
            "#if HAS_EMBED\n#endif /* __has_embed */\n",
            "#error \"use __has_embed here\"\n",
            "int embed;\n",
        ] {
            // A `#define` keeps the name that it defines; nothing else is found.
            let found = TextScan {
                defined: vec![],
                ..scan(text)
            };
            assert_eq!(found, TextScan::default(), "{text:?}");
        }
    }

    #[test]
    fn a_literal_probe_is_recorded() {
        use ProbeForm::*;
        use ProbeKind::*;
        for (text, wanted) in [
            (
                "#if __has_include(\"a.h\")\n#endif\n",
                vec![literal(Include, Quoted, "a.h")],
            ),
            (
                "#elif __has_include( <sys/mman.h> )\n",
                vec![literal(Include, Angle, "sys/mman.h")],
            ),
            (
                "#if X && __has_include_next(<stdint.h>)\n",
                vec![literal(IncludeNext, Angle, "stdint.h")],
            ),
            (
                "#elif __has_include__(<a.h>)\n",
                vec![literal(Include, Angle, "a.h")],
            ),
            (
                "#  if __has_include(<a.h>) /* x */ && __has_include /**/ (\"b.h\")\n",
                vec![
                    literal(Include, Angle, "a.h"),
                    literal(Include, Quoted, "b.h"),
                ],
            ),
            (
                "#if defined(__has_include) && __has_include(<a.h>)\n",
                vec![literal(Include, Angle, "a.h")],
            ),
            (
                "#if __has_include(<a.h>) || \\\n    __has_include_next(<b.h>)\n",
                vec![
                    literal(Include, Angle, "a.h"),
                    literal(IncludeNext, Angle, "b.h"),
                ],
            ),
        ] {
            let found = scan(text);
            assert_eq!(found.probes, wanted, "{text:?}");
            assert!(!found.non_literal_probe, "{text:?}");
            assert_eq!(found.refusal(true), None, "{text:?}");
        }
    }

    #[test]
    fn a_probe_whose_name_a_macro_makes_is_not_literal() {
        for text in [
            "#if __has_include(HDR)\n#endif\n",
            "#if __has_include_next(MACRO)\n",
            "#define HAS(x) __has_include(x)\n",
            "#define HAS_A __has_include(\"a.h\")\n",
            "#define HAS_A __has_include_next(<a.h>)\n",
            "#define HAS(x) __has_include(<x.h>)\n",
            "#define HAS(x) __has_include(<a/x>)\n",
            "#define HAS(x) __has_include(<#x>)\n",
            "#define HAS(a, b) __has_include(<a##b>)\n",
            "#define HAS_A __has_include(< a.h >)\n",
            "#define HAS_A __has_include(<a.h> + 1)\n",
            "#define HAS_A __has_include(<a.h)\n",
            "#define HAS_A __has_include(A_H)\n",
            "#define CAT(a, b) a##b\n#if CAT(__has_include, _next)(<a.h>)\n",
            "#define LP (\n#if __has_include LP <a.h>)\n",
            "#if __has_include(\"a\" \"b.h\")\n",
            "#if __has_include(<a.h> + 1)\n",
            "#if __has_include(<a.h\n",
            "#if __has_include(\n",
            "#if __has_include(<a.h>) && __has_include(B)\n",
            "#define __has_include_x(x) 0\n#if __has_include(X)\n",
            "#if X /* a comment\n over lines */ || __has_include(H)\n",
            "#if V >= 1'000 && __has_include(H)\n",
        ] {
            let found = scan(text);
            assert!(found.non_literal_probe, "{text:?}");
            assert_eq!(found.refusal(true), Some(PROBE), "{text:?}");
        }
    }

    /// An angle probe in a `#define` body is kept with the identifiers of its name, which the
    /// entry write checks against the macros of the compile; the names that `#define` lines
    /// define are kept too.
    #[test]
    fn an_angle_probe_in_a_macro_body_is_kept_with_its_identifiers() {
        let text = "#ifndef USE_TBB\n#  define USE_TBB __has_include(<tbb/tbb.h>)\n#endif\n\
                    #define HAS(x) (x && __has_include( <sys/a-b.h> ))\n#undef GONE\n";
        let found = scan(text);
        assert!(!found.non_literal_probe);
        assert!(found.probes.is_empty(), "{:?}", found.probes);
        let kept: Vec<(String, Vec<String>)> = (found.macro_probes.iter())
            .map(|m| {
                assert_eq!(
                    (m.probe.kind, m.probe.form),
                    (ProbeKind::Include, ProbeForm::Angle)
                );
                let name = String::from_utf8_lossy(&m.probe.name).into_owned();
                let identifiers = (m.identifiers.iter())
                    .map(|n| String::from_utf8_lossy(n).into_owned())
                    .collect();
                (name, identifiers)
            })
            .collect();
        let words = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            kept,
            [
                ("tbb/tbb.h".to_owned(), words(&["tbb", "tbb", "h"])),
                ("sys/a-b.h".to_owned(), words(&["sys", "a", "b", "h"])),
            ]
        );
        let defined: Vec<_> = (found.defined.iter())
            .map(|n| String::from_utf8_lossy(n).into_owned())
            .collect();
        assert_eq!(defined, ["HAS", "USE_TBB"]);
    }

    #[test]
    fn the_names_of_define_arguments_are_found() {
        let args: Vec<OsString> = [
            "-DA", "-DB=1", "-D", "C=2", "-DF(x)=x", "-UG", "-U", "H", "-Iinc", "-include", "x.h",
        ]
        .iter()
        .map(OsString::from)
        .collect();
        let names: Vec<_> = (define_names(args.iter().map(OsString::as_os_str)).iter())
            .map(|n| String::from_utf8_lossy(n).into_owned())
            .collect();
        assert_eq!(names, ["A", "B", "C", "F", "G", "H"]);
    }

    #[test]
    fn a_name_that_is_not_a_probe_is_neither() {
        for text in [
            "#define __has_include(x) 0\n",
            "#  define __has_include_next(x) 0\n",
            "#undef __has_include\n",
            "#ifndef __has_include\n#endif\n",
            "#ifdef __has_include_next\n#endif\n",
            "#if defined(__has_include)\n",
            "#if defined __has_include\n",
            "#endif /* __has_include_next */\n",
            "#endif // __has_include(FOO)\n",
            "#error \"Your SDK is too old: the __has_include check should move\"\n",
            "#error the __has_include check should move\n",
            "#define X(__has_include) 1\n",
            "#define X(_, __has_) 1\n",
            "#ifdef __has_\n#endif\n",
            "#elifndef _\n",
            "#if defined( /* c */ __has_include_next )\n",
            "#undef __has_\n",
            "#pragma push_macro(\"_\")\n",
            "#define has_include include\n",
            "int x = my__has_include(Y);\n",
        ] {
            let found = scan(text);
            assert!(!found.non_literal_probe, "{text:?}");
            assert!(found.probes.is_empty(), "{text:?}: {:?}", found.probes);
        }
    }

    #[test]
    fn a_time_macro_anywhere_is_found() {
        for text in [
            "const char *t = __TIME__;\n",
            "const char *d = __DATE__;\n",
            "const char *s = __TIMESTAMP__;\n",
            "// built on __DATE__\n",
            "#define STAMP __TIME__\n",
            "const char *t = __TI\\\nME__;\n",
        ] {
            let found = scan(text);
            assert!(found.time_macro, "{text:?}");
            assert_eq!(found.refusal(true), Some(TIME_MACRO), "{text:?}");
            assert_eq!(found.refusal(false), None, "{text:?}: the time rule is off");
        }
        assert!(!scan("int __TIME = 1; int __DATE_;\n").time_macro);
    }

    #[test]
    fn the_refusal_names_the_first_rule() {
        let all = scan("#embed \"d\"\n#if __has_include(X)\n#endif\n__TIME__\n");
        assert_eq!(all.refusal(true), Some(TIME_MACRO));
        assert_eq!(all.refusal(false), Some(EMBED));
        let probe = scan("#if __has_include(X)\n#endif\n");
        assert_eq!(probe.refusal(true), Some(PROBE));
    }

    #[test]
    fn the_assembler_rule_finds_incbin_and_include() {
        for text in [
            ".incbin \"x\"",
            ".incbin\t\"x\"",
            ".incbin  \"x\"",
            ".incbin x",
            ".incbin BLOB",
            "__asm__(\".incbin\\t\\\"x\\\"\");",
            "__asm__(\".incbin \\\"x\\\"\");",
            ".incbin",
            ".include \"x.s\"",
            ".include\t\"x.s\"",
            "__asm__(\".include \\\"x.s\\\"\");",
            "__asm__(\".include\\t\\\"x.s\\\"\");",
        ] {
            assert!(assembler_reads_file(text.as_bytes()), "{text:?}");
        }
        for text in [
            "s.incbin(x);",
            "s.incbin (x);",
            "s.include(x);",
            "s.includes = 1;",
            "x.include_dirs;",
            "int incbin;",
            "cfg.include = 1;",
            "x.include;",
            "f(x.include)",
            "a.include.b",
        ] {
            assert!(!assembler_reads_file(text.as_bytes()), "{text:?}");
        }
    }
}
