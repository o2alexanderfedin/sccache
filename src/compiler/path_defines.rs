//! Rule K: a `-D` or `-U` value that holds a basedir does not split the key when the value
//! cannot reach the object.
//!
//! A path of the project in a `-D` value gives each folder its own key, also when the code never
//! uses the macro. The preprocessor puts a used value into the text, and the text is in the key.
//! So when the text holds no basedir, the basedirs can leave the `-D`/`-U` values of the key
//! (ccache leaves `-D` out of its hash in preprocessor mode for the same reason). Some flags let
//! a value reach the object without the text (macro debug info, a recorded command line, PCH,
//! modules), or make a text in which a used macro stays unexpanded. With these, the values go
//! into the key as written. Any doubt gives the per-folder key: a miss, never a wrong hit.

use crate::compiler::Language;
use crate::compiler::c::{CCompilerKind, ParsedArguments};
use std::ffi::{OsStr, OsString};
use std::path::Path;

/// How the define values (`-D`, `-U` and their other spellings, see [`define_body`]) of a
/// compile go into the key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DefinesInKey {
    /// No `-D`/`-U` value names a basedir, or the rule does not apply to this compiler: the key
    /// is made as before.
    AsBefore,
    /// The basedirs leave the `-D`/`-U` values: see [`key_args`].
    WithoutBasedirs,
    /// The `-D`/`-U` values go into the key as written, with no basedir stripped, for the reason
    /// given.
    AsWritten(&'static str),
}

/// What [`decide`] looks at.
pub(crate) struct Compile<'a> {
    pub args: &'a ParsedArguments,
    pub kind: CCompilerKind,
    /// The text keeps macro names (clang `-frewrite-includes`, gcc `-fdirectives-only`).
    pub rewrite_includes_only: bool,
    pub cwd: &'a Path,
    /// The preprocessed text.
    pub text: &'a [u8],
    /// What the preprocessor wrote to stderr.
    pub stderr: &'a [u8],
    pub basedirs: &'a [Vec<u8>],
}

/// Decide how the `-D` and `-U` values of `compile` go into the key.
pub(crate) fn decide(compile: &Compile<'_>) -> DefinesInKey {
    let bare = bare_spellings(compile.basedirs);
    let defines = match decide_on_args(
        compile.args,
        &compile.kind,
        compile.rewrite_includes_only,
        compile.cwd,
        &bare,
    ) {
        Ok(defines) => defines,
        Err(decision) => return decision,
    };
    if text_names_basedir(compile.text, compile.basedirs) {
        return DefinesInKey::AsWritten("a basedir is in the preprocessed text");
    }
    if memchr::memmem::find(compile.text, b"pragma GCC pch_preprocess").is_some() {
        return DefinesInKey::AsWritten("the text uses a precompiled header");
    }
    let names: Vec<&[u8]> = defines.iter().map(|define| define.name).collect();
    if pragma_names(compile.text, &names) {
        return DefinesInKey::AsWritten("a pragma line names a path define");
    }
    if defines.iter().any(|define| {
        !define.value.is_empty() && memchr::memmem::find(compile.stderr, define.value).is_some()
    }) {
        return DefinesInKey::AsWritten("the preprocessor output on stderr names a path define");
    }
    DefinesInKey::WithoutBasedirs
}

/// The decision that the arguments alone give, before the text is known: `Err` with the
/// decision, or `Ok` with the path defines when the text must decide.
fn decide_on_args<'a>(
    args: &'a ParsedArguments,
    kind: &CCompilerKind,
    rewrite_includes_only: bool,
    cwd: &Path,
    bare: &[&[u8]],
) -> Result<Vec<PathDefine<'a>>, DefinesInKey> {
    // Windows: the basedirs are normalized there, and a plain search would not find them.
    if cfg!(windows)
        || bare.is_empty()
        || bare.iter().any(|b| b.is_empty())
        || !matches!(kind, CCompilerKind::Gcc | CCompilerKind::Clang)
    {
        return Err(DefinesInKey::AsBefore);
    }
    let defines = path_defines(&args.common_args, bare);
    let through_preprocessor = preprocessor_key_args(args)
        .iter()
        .any(|arg| holds_any(arg.as_encoded_bytes(), bare));
    if defines.is_empty() && !through_preprocessor {
        return Err(DefinesInKey::AsBefore);
    }
    if let Some(reason) = flags_keep_defines(args, rewrite_includes_only, cwd) {
        return Err(DefinesInKey::AsWritten(reason));
    }
    Ok(defines)
}

/// Why the defines of `args` go into the key as written whatever the text is, or `None`. The
/// direct-mode key strips the basedirs from the define values, so with such a reason a
/// direct-mode entry would give another folder the object of this one.
pub(crate) fn as_written_before_text(
    args: &ParsedArguments,
    kind: CCompilerKind,
    rewrite_includes_only: bool,
    cwd: &Path,
    basedirs: &[Vec<u8>],
) -> Option<&'static str> {
    let bare = bare_spellings(basedirs);
    match decide_on_args(args, &kind, rewrite_includes_only, cwd, &bare) {
        Err(DefinesInKey::AsWritten(reason)) => Some(reason),
        _ => None,
    }
}

/// The key arguments: `args` with every basedir spelling removed from each define value (see
/// [`define_body`]). Other arguments do not change. Only [`DefinesInKey::WithoutBasedirs`] uses
/// it, and [`decide`] gives that only when no flag such as `-Xclang` is in `args`.
pub(crate) fn key_args(args: &[OsString], basedirs: &[Vec<u8>]) -> Vec<OsString> {
    let bare = bare_spellings(basedirs);
    args.iter()
        .map(|arg| match arg.to_str() {
            Some(text) if define_body(arg.as_encoded_bytes()).is_some() => {
                OsString::from(remove_spellings(text, &bare))
            }
            _ => arg.clone(),
        })
        .collect()
}

/// The `-Wp,...` and `-Xpreprocessor <arg>` arguments of `args`. They are not in the key of
/// sccache, so with [`DefinesInKey::AsWritten`] they go into it as written: a `-Wp,-D` value can
/// reach the object as a `-D` value can.
pub(crate) fn preprocessor_key_args(args: &ParsedArguments) -> Vec<OsString> {
    let mut out = Vec::new();
    let mut take_next = false;
    for arg in &args.preprocessor_args {
        let bytes = arg.as_encoded_bytes();
        if take_next || bytes == b"-Wp" || bytes.starts_with(b"-Wp,") {
            out.push(arg.clone());
        }
        take_next = bytes == b"-Xpreprocessor";
        if take_next {
            out.push(arg.clone());
        }
    }
    out
}

/// A `-D` or `-U` argument whose value holds a basedir.
struct PathDefine<'a> {
    /// The macro name.
    name: &'a [u8],
    /// The value with no quotes around it: the text that a replayed message would show.
    value: &'a [u8],
}

/// The define arguments of `args` (see [`define_body`]) that hold a bare spelling. A define
/// after `-Xclang` counts too: the parser joins `-Xclang -D -Xclang X` into `-Xclang -DX`.
fn path_defines<'a>(args: &'a [OsString], bare: &[&[u8]]) -> Vec<PathDefine<'a>> {
    let mut out = Vec::new();
    for arg in args {
        let bytes = arg.as_encoded_bytes();
        if let Some(body) = define_body(bytes).filter(|_| holds_any(bytes, bare)) {
            let (name, value) = match memchr::memchr(b'=', body) {
                Some(n) => (&body[..n], &body[n + 1..]),
                None => (body, &body[body.len()..]),
            };
            let name = name.split(|&b| b == b'(').next().unwrap_or(name);
            let value = value
                .strip_prefix(b"\"")
                .and_then(|v| v.strip_suffix(b"\""))
                .unwrap_or(value);
            out.push(PathDefine { name, value });
        }
    }
    out
}

/// The `NAME[=VALUE]` part of a define argument: `-DNAME`, `-UNAME`, and the long spellings
/// `--define-macro=NAME` and `--undefine-macro=NAME` that gcc and clang take as `-D` and `-U`.
/// `None` when `arg` is no define. The parser joins `-D NAME` into `-DNAME`; a long spelling
/// with its value in the next argument is not cached (the value reads as a second input).
pub(crate) fn define_body(arg: &[u8]) -> Option<&[u8]> {
    if arg.starts_with(b"-D") || arg.starts_with(b"-U") {
        return Some(&arg[2..]);
    }
    arg.strip_prefix(b"--define-macro=")
        .or_else(|| arg.strip_prefix(b"--undefine-macro="))
}

/// The basedirs without their trailing separator, longest first.
fn bare_spellings(basedirs: &[Vec<u8>]) -> Vec<&[u8]> {
    let mut bare: Vec<&[u8]> = basedirs
        .iter()
        .map(|b| b.strip_suffix(b"/").or(b.strip_suffix(b"\\")).unwrap_or(b))
        .collect();
    bare.sort_by_key(|b| std::cmp::Reverse(b.len()));
    bare
}

fn holds_any(bytes: &[u8], bare: &[&[u8]]) -> bool {
    bare.iter()
        .any(|b| memchr::memmem::find(bytes, b).is_some())
}

/// `text` with each bare spelling removed where a path component ends after it, so that
/// `/root/p/a` and `/root/p` lose the folder and `/root/px` keeps it.
fn remove_spellings(text: &str, bare: &[&[u8]]) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    'outer: while i < bytes.len() {
        for b in bare {
            if bytes[i..].starts_with(b) {
                let next = bytes.get(i + b.len());
                let ends = next.is_none_or(|c| !(c.is_ascii_alphanumeric() || b"._-~".contains(c)));
                if ends {
                    i += b.len();
                    continue 'outer;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    // Only whole ASCII spellings were removed from valid UTF-8.
    String::from_utf8(out).unwrap_or_else(|_| text.to_owned())
}

/// Why a flag of `args` lets a `-D` value reach the object without the text, or makes a text in
/// which a used macro stays unexpanded.
fn flags_keep_defines(
    args: &ParsedArguments,
    rewrite_includes_only: bool,
    cwd: &Path,
) -> Option<&'static str> {
    if rewrite_includes_only {
        return Some("rewrite_includes_only mode keeps macro names in the text");
    }
    match args.language {
        Language::CHeader
        | Language::CxxHeader
        | Language::ObjectiveCHeader
        | Language::ObjectiveCxxHeader
        | Language::GenericHeader => return Some("a header compile makes a precompiled header"),
        Language::CxxModule => return Some("a module compile"),
        _ => {}
    }
    let input = args.input.as_os_str().as_encoded_bytes();
    if input.ends_with(b".gch") || input.ends_with(b".pch") {
        return Some("a precompiled header");
    }
    let all = args
        .common_args
        .iter()
        .chain(&args.preprocessor_args)
        .chain(&args.arch_args)
        .chain(&args.unhashed_args);
    let mut include_next = false;
    for arg in all {
        let a = arg.as_encoded_bytes();
        if include_next && pch_beside(cwd, arg) {
            return Some("an -include file has a precompiled header beside it");
        }
        include_next = a == b"-include";
        if let Some(reason) = flag_reason(a) {
            return Some(reason);
        }
    }
    None
}

fn flag_reason(a: &[u8]) -> Option<&'static str> {
    const MACRO_DEBUG: &[&[u8]] = &[
        b"-g3",
        b"-ggdb3",
        b"-gstabs3",
        b"-gstabs+3",
        b"-gxcoff3",
        b"-gxcoff+3",
        b"-gvms3",
        b"-fdebug-macro",
    ];
    const RECORD: &[&[u8]] = &[
        b"-grecord-command-line",
        b"-frecord-command-line",
        b"-grecord-gcc-switches",
        b"-frecord-gcc-switches",
        b"-gcodeview-command-line",
    ];
    // clang stores the command line of `-cc1` in the object with embedded bitcode.
    const RECORD_PREFIX: &[&[u8]] = &[b"-fembed-bitcode"];
    const UNEXPANDED: &[&[u8]] = &[b"-frewrite-includes", b"-fdirectives-only"];
    const MODULES: &[&[u8]] = &[
        b"-fmodule",
        b"-fprebuilt-module-path",
        b"-fbuiltin-module-map",
        b"-fimplicit-module-maps",
        b"-fcxx-modules",
    ];
    if MACRO_DEBUG.contains(&a) {
        Some("macro debug info records each define")
    } else if RECORD.contains(&a) || RECORD_PREFIX.iter().any(|r| a.starts_with(r)) {
        Some("the object records the command line")
    } else if a.starts_with(b"-include-pch")
        || a.starts_with(b"-emit-pch")
        || a.starts_with(b"-fpch")
        || a.ends_with(b".gch")
        || a.ends_with(b".pch")
    {
        Some("a precompiled header")
    } else if a == b"-Wp" || a.starts_with(b"-Wp,") || a == b"-Xpreprocessor" {
        Some("-Wp or -Xpreprocessor passes arguments past the parser")
    } else if a == b"-Xclang" {
        Some("-Xclang passes arguments past the parser")
    } else if UNEXPANDED.contains(&a) {
        Some("the text keeps macro names")
    } else if MODULES.iter().any(|m| a.starts_with(m)) {
        Some("a module can depend on the macros")
    } else {
        None
    }
}

/// True when gcc or clang would use a precompiled header for `-include <path>`.
fn pch_beside(cwd: &Path, path: &OsStr) -> bool {
    let path = cwd.join(path);
    [".gch", ".pch"].iter().any(|ext| {
        let mut p = path.clone().into_os_string();
        p.push(ext);
        Path::new(&p).exists()
    })
}

/// True when a bare spelling is anywhere in `text` outside a line marker. A `#pragma` line
/// counts, and so does a match with no boundary before it.
fn text_names_basedir(text: &[u8], basedirs: &[Vec<u8>]) -> bool {
    bare_spellings(basedirs).iter().any(|bare| {
        memchr::memmem::find_iter(text, bare).any(|pos| {
            let line_start = memchr::memrchr(b'\n', &text[..pos]).map_or(0, |n| n + 1);
            !is_line_marker(&text[line_start..pos])
        })
    })
}

/// True when the line that starts with `line` is a line marker (`# 12 "..."` or `#line`).
fn is_line_marker(line: &[u8]) -> bool {
    let Some(directive) = line.trim_ascii_start().strip_prefix(b"#") else {
        return false;
    };
    let directive = directive.trim_ascii_start();
    directive.first().is_some_and(u8::is_ascii_digit) || directive.starts_with(b"line")
}

/// True when one of `names` is an identifier on a `#pragma` line of `text`. clang keeps the
/// arguments of some pragmas (`#pragma clang attribute`) unexpanded in its `-E` output.
fn pragma_names(text: &[u8], names: &[&[u8]]) -> bool {
    let ident = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
    let names_one = |line: &[u8], name: &[u8]| {
        !name.is_empty()
            && memchr::memmem::find_iter(line, name).any(|pos| {
                let before = pos.checked_sub(1).map(|p| &line[p]);
                let after = line.get(pos + name.len());
                !before.is_some_and(ident) && !after.is_some_and(ident)
            })
    };
    memchr::memmem::find_iter(text, b"pragma").any(|pos| {
        let start = memchr::memrchr(b'\n', &text[..pos]).map_or(0, |n| n + 1);
        let end = memchr::memchr(b'\n', &text[pos..]).map_or(text.len(), |n| pos + n);
        let is_pragma = text[start..pos]
            .trim_ascii()
            .strip_prefix(b"#")
            .is_some_and(|rest| rest.trim_ascii().is_empty());
        is_pragma && names.iter().any(|name| names_one(&text[start..end], name))
    })
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::compiler::{CompilerArguments, clang, gcc};

    fn basedirs() -> Vec<Vec<u8>> {
        vec![b"/root/p/".to_vec(), b"/private/root/p/".to_vec()]
    }

    fn os(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    fn parse(args: &[&str], cwd: &Path) -> ParsedArguments {
        let args = os(args);
        let info = (&gcc::ARGS[..], &clang::ARGS[..]);
        match gcc::parse_arguments(&args, cwd, info, false, CCompilerKind::Clang) {
            CompilerArguments::Ok(parsed) => parsed,
            other => panic!("{args:?} does not parse: {other:?}"),
        }
    }

    /// The decision for a clang compile of `args` whose text is `text`.
    fn decide_on(args: &[&str], text: &str) -> DefinesInKey {
        decide_with(
            args,
            text,
            "",
            false,
            CCompilerKind::Clang,
            Path::new("/nowhere"),
        )
    }

    fn decide_with(
        args: &[&str],
        text: &str,
        stderr: &str,
        rewrite_includes_only: bool,
        kind: CCompilerKind,
        cwd: &Path,
    ) -> DefinesInKey {
        let parsed = parse(args, cwd);
        let basedirs = basedirs();
        decide(&Compile {
            args: &parsed,
            kind,
            rewrite_includes_only,
            cwd,
            text: text.as_bytes(),
            stderr: stderr.as_bytes(),
            basedirs: &basedirs,
        })
    }

    const UNUSED: &str = "-DX=\"/root/p/a\"";
    const PLAIN_TEXT: &str = "# 1 \"/root/p/src/w.c\"\nint w(void) { return 1; }\n";

    fn as_written(decision: DefinesInKey) -> bool {
        matches!(decision, DefinesInKey::AsWritten(_))
    }

    #[test]
    fn key_args_remove_the_basedir_from_define_values_only() {
        let args = os(&[
            "-DX=\"/root/p/a\"",
            "-DY=/root/p/b",
            "-DZ=\"/private/root/p\"",
            "-UW/root/p",
            "-DOTHER=\"/root/px/a\"",
            "-DPLAIN=1",
            "-I/root/p/include",
            "-Xclang",
            "-DQ=\"/root/p/q\"",
            "-c",
        ]);
        // Every define argument loses the basedir: `decide` gives `WithoutBasedirs` only when no
        // flag such as `-Xclang` is there, so `key_args` has one rule for all defines.
        let want = os(&[
            "-DX=\"/a\"",
            "-DY=/b",
            "-DZ=\"\"",
            "-UW",
            "-DOTHER=\"/root/px/a\"",
            "-DPLAIN=1",
            "-I/root/p/include",
            "-Xclang",
            "-DQ=\"/q\"",
            "-c",
        ]);
        assert_eq!(key_args(&args, &basedirs()), want);
    }

    #[test]
    fn key_args_of_two_folders_agree() {
        let one = os(&["-DX=\"/one/p/a\""]);
        let two = os(&["-DX=\"/two/longer/p/a\""]);
        assert_eq!(
            key_args(&one, &[b"/one/p/".to_vec()]),
            key_args(&two, &[b"/two/longer/p/".to_vec()])
        );
    }

    #[test]
    fn the_text_search_counts_pragmas_and_paths_without_a_boundary() {
        let b = basedirs();
        assert!(text_names_basedir(b"x = \"/root/p/a\";\n", &b));
        assert!(text_names_basedir(b"#pragma message(\"/root/p/a\")\n", &b));
        assert!(text_names_basedir(b"x = \"-I/root/p/a\";\n", &b));
        assert!(text_names_basedir(b"x = \"file:///root/p\";\n", &b));
        assert!(text_names_basedir(b"x = \"PATH=a:/root/p\";\n", &b));
        assert!(text_names_basedir(b"x = \"/private/root/p/a\";\n", &b));
        // Not a basedir: line markers and other folders.
        assert!(!text_names_basedir(PLAIN_TEXT.as_bytes(), &b));
        assert!(!text_names_basedir(
            b"#line 3 \"/root/p/w.h\"\nint a;\n",
            &b
        ));
        assert!(!text_names_basedir(b"  # 2 \"/root/p/w.h\" 1\n", &b));
        assert!(!text_names_basedir(b"x = \"/root/q\";\n", &b));
    }

    #[test]
    fn an_unused_path_define_leaves_the_key() {
        let args = ["-c", "w.c", UNUSED, "-g", "-O2", "-o", "w.o"];
        assert_eq!(decide_on(&args, PLAIN_TEXT), DefinesInKey::WithoutBasedirs);
        let bare = ["-c", "w.c", "-DX=/root/p/a", "-U/root/p", "-o", "w.o"];
        assert_eq!(decide_on(&bare, PLAIN_TEXT), DefinesInKey::WithoutBasedirs);
    }

    #[test]
    fn a_compile_with_no_path_define_is_as_before() {
        let args = ["-c", "w.c", "-DX=1", "-DY=\"/elsewhere/a\"", "-o", "w.o"];
        assert_eq!(decide_on(&args, PLAIN_TEXT), DefinesInKey::AsBefore);
        // Other compilers: the rule is for gcc and clang only.
        let path = ["-c", "w.c", UNUSED, "-o", "w.o"];
        let msvc = decide_with(
            &path,
            PLAIN_TEXT,
            "",
            false,
            CCompilerKind::Msvc,
            Path::new("/"),
        );
        assert_eq!(msvc, DefinesInKey::AsBefore);
        let nvcc = decide_with(
            &path,
            PLAIN_TEXT,
            "",
            false,
            CCompilerKind::Nvcc,
            Path::new("/"),
        );
        assert_eq!(nvcc, DefinesInKey::AsBefore);
    }

    #[test]
    fn a_path_in_the_text_keeps_the_defines_as_written() {
        let args = ["-c", "w.c", UNUSED, "-o", "w.o"];
        for text in [
            "const char *x = \"/root/p/a\";\n",
            "#pragma message(\"/root/p/a\")\nint a;\n",
            "const char *x = \"-I/root/p/a\";\n",
            "const wchar_t *x = L\"/root/p/a\";\n",
            "int n = sizeof(\"/root/p/a\");\n",
        ] {
            assert!(as_written(decide_on(&args, text)), "{text}");
        }
    }

    #[test]
    fn a_define_named_on_a_pragma_line_keeps_the_defines_as_written() {
        let args = ["-c", "w.c", UNUSED, "-o", "w.o"];
        let text =
            "#pragma clang attribute push(__attribute__((annotate(X))), apply_to=function)\n";
        assert!(as_written(decide_on(&args, text)));
        // Another name on a pragma line is no reason.
        let other =
            "#pragma clang attribute push(__attribute__((annotate(XY))), apply_to=function)\n";
        assert_eq!(decide_on(&args, other), DefinesInKey::WithoutBasedirs);
    }

    #[test]
    fn a_define_value_in_the_stderr_keeps_the_defines_as_written() {
        let args = ["-c", "w.c", UNUSED, "-o", "w.o"];
        let stderr =
            "<command line>:1:9: note: previous definition is here\n#define X \"/root/p/a\"\n";
        let cwd = Path::new("/");
        let d = decide_with(&args, PLAIN_TEXT, stderr, false, CCompilerKind::Clang, cwd);
        assert!(as_written(d));
    }

    #[test]
    fn each_flag_that_lets_a_value_reach_the_object_keeps_the_defines_as_written() {
        for flags in [
            &["-g3"][..],
            &["-ggdb3"],
            &["-gdwarf-4", "-g3"],
            &["-fdebug-macro"],
            &["-grecord-command-line"],
            &["-frecord-command-line"],
            &["-grecord-gcc-switches"],
            &["-frecord-gcc-switches"],
            &["-fembed-bitcode"],
            &["-fembed-bitcode=all"],
            &["-fembed-bitcode-marker"],
            &["-include-pch", "pre.pch"],
            &["-Xclang", "-emit-pch"],
            &["-fpch-preprocess"],
            &["-Wp,-DY=1"],
            &["-Xpreprocessor", "-DY=1"],
            &["-Xclang", "-DQ=1"],
            &["-frewrite-includes"],
            &["-fdirectives-only"],
            &["-fmodule-file=m.pcm"],
            &["-fmodule-map-file=module.modulemap"],
        ] {
            let mut args = vec!["-c", "w.c", UNUSED, "-o", "w.o"];
            args.extend_from_slice(flags);
            assert!(as_written(decide_on(&args, PLAIN_TEXT)), "{flags:?}");
            // The control: the same flags with no path define are as before.
            let mut none = vec!["-c", "w.c", "-DX=1", "-o", "w.o"];
            none.extend_from_slice(flags);
            assert_eq!(
                decide_on(&none, PLAIN_TEXT),
                DefinesInKey::AsBefore,
                "{flags:?}"
            );
        }
    }

    #[test]
    fn a_path_define_through_the_preprocessor_flags_goes_into_the_key_as_written() {
        for flags in [
            &["-Wp,-DX=\"/root/p/a\""][..],
            &["-Xpreprocessor", "-DX=/root/p/a"],
        ] {
            let mut args = vec!["-c", "w.c", "-o", "w.o"];
            args.extend_from_slice(flags);
            assert!(as_written(decide_on(&args, PLAIN_TEXT)), "{flags:?}");
            let parsed = parse(&args, Path::new("/"));
            let key: Vec<String> = preprocessor_key_args(&parsed)
                .iter()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert_eq!(key.concat(), flags.concat(), "{flags:?}");
        }
        // Other preprocessor arguments stay out of the key.
        let parsed = parse(
            &["-c", "w.c", "-I/root/p/include", "-o", "w.o"],
            Path::new("/"),
        );
        assert!(preprocessor_key_args(&parsed).is_empty());
    }

    /// The decision for each spelling of `spellings`, alone and with flags that let a value
    /// reach the object: none may be as before, and each with such a flag is as written.
    fn assert_seen(spellings: &[&[&str]]) {
        for spelling in spellings {
            for flags in [&[][..], &["-g3"], &["-frecord-command-line"]] {
                let mut args = vec!["-c", "w.c", "-o", "w.o"];
                args.extend_from_slice(spelling);
                args.extend_from_slice(flags);
                let d = decide_on(&args, PLAIN_TEXT);
                assert_ne!(d, DefinesInKey::AsBefore, "{spelling:?} {flags:?}");
                if !flags.is_empty() {
                    assert!(as_written(d), "{spelling:?} {flags:?}");
                }
            }
        }
    }

    /// A define given through `-Xclang` (glued, or as two `-Xclang` values) is a path define.
    #[test]
    fn a_path_define_through_xclang_is_seen() {
        assert_seen(&[
            &["-Xclang", "-DX=/root/p/a"],
            &["-Xclang", "-D", "-Xclang", "X=/root/p/a"],
            &["-Xclang", "-U/root/p"],
        ]);
        // -Xclang is itself a reason to keep the defines as written.
        assert!(as_written(decide_on(
            &["-c", "w.c", "-Xclang", "-DX=/root/p/a", "-o", "w.o"],
            PLAIN_TEXT
        )));
    }

    /// The long spellings `--define-macro=` and `--undefine-macro=` are path defines.
    #[test]
    fn a_long_path_define_is_seen() {
        assert_seen(&[
            &["--define-macro=X=/root/p/a"],
            &["--undefine-macro=/root/p"],
        ]);
    }

    /// The parser joins `-D X` into `-DX`, so it is seen as `-DX` is.
    #[test]
    fn a_separated_path_define_is_seen() {
        assert_seen(&[&["-D", "X=/root/p/a"], &["-U", "/root/p"]]);
    }

    /// The pragma and stderr checks find the name and value of a long define.
    #[test]
    fn the_text_checks_read_a_long_define() {
        let args = ["-c", "w.c", "--define-macro=X=\"/root/p/a\"", "-o", "w.o"];
        assert_eq!(decide_on(&args, PLAIN_TEXT), DefinesInKey::WithoutBasedirs);
        let text =
            "#pragma clang attribute push(__attribute__((annotate(X))), apply_to=function)\n";
        assert!(as_written(decide_on(&args, text)));
        let stderr =
            "<command line>:1:9: note: previous definition is here\n#define X \"/root/p/a\"\n";
        let cwd = Path::new("/");
        let d = decide_with(&args, PLAIN_TEXT, stderr, false, CCompilerKind::Clang, cwd);
        assert!(as_written(d));
    }

    /// `--define-macro` with its value in the next argument is not cached at all: the value
    /// reads as a second input.
    #[test]
    fn a_separated_long_define_is_not_cached() {
        let args = os(&["-c", "w.c", "--define-macro", "X=/root/p/a", "-o", "w.o"]);
        let info = (&gcc::ARGS[..], &clang::ARGS[..]);
        let parsed = gcc::parse_arguments(&args, Path::new("/"), info, false, CCompilerKind::Clang);
        assert!(!matches!(parsed, CompilerArguments::Ok(_)), "{parsed:?}");
    }

    #[test]
    fn key_args_remove_the_basedir_from_long_define_values() {
        let args = os(&["--define-macro=X=/root/p/a", "--undefine-macro=/root/p"]);
        let want = os(&["--define-macro=X=/a", "--undefine-macro="]);
        assert_eq!(key_args(&args, &basedirs()), want);
    }

    #[test]
    fn rewrite_includes_only_keeps_the_defines_as_written() {
        let args = ["-c", "w.c", UNUSED, "-o", "w.o"];
        let cwd = Path::new("/");
        let d = decide_with(&args, PLAIN_TEXT, "", true, CCompilerKind::Clang, cwd);
        assert!(as_written(d));
        let d = decide_with(&args, PLAIN_TEXT, "", true, CCompilerKind::Gcc, cwd);
        assert!(as_written(d));
    }

    #[test]
    fn a_precompiled_header_keeps_the_defines_as_written() {
        // A header compile makes a PCH.
        let header = ["-x", "c-header", "-c", "w.h", UNUSED, "-o", "w.h.gch"];
        assert!(as_written(decide_on(&header, PLAIN_TEXT)));
        // gcc finds `pre.h.gch` beside `pre.h` by itself.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("pre.h"), "").unwrap();
        let args = ["-c", "w.c", "-include", "pre.h", UNUSED, "-o", "w.o"];
        let without = decide_with(
            &args,
            PLAIN_TEXT,
            "",
            false,
            CCompilerKind::Clang,
            dir.path(),
        );
        assert_eq!(without, DefinesInKey::WithoutBasedirs);
        std::fs::write(dir.path().join("pre.h.gch"), "").unwrap();
        let with = decide_with(
            &args,
            PLAIN_TEXT,
            "",
            false,
            CCompilerKind::Clang,
            dir.path(),
        );
        assert!(as_written(with));
        // The text of `-fpch-preprocess`.
        let text = "#pragma GCC pch_preprocess \"pre.h.gch\"\nint a;\n";
        let plain = ["-c", "w.c", UNUSED, "-o", "w.o"];
        assert!(as_written(decide_on(&plain, text)));
    }
}
