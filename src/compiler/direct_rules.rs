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

#[cfg(test)]
mod test {
    use super::*;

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
}
