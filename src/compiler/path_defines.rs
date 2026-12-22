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
use std::ffi::OsString;
use std::path::Path;

/// How the `-D` and `-U` values of a compile go into the key.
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
    let _ = compile;
    DefinesInKey::AsBefore
}

/// The key arguments: `args` with every basedir spelling removed from the `-D` and `-U` values.
/// Other arguments, and a `-D` that follows `-Xclang`, do not change.
pub(crate) fn key_args(args: &[OsString], basedirs: &[Vec<u8>]) -> Vec<OsString> {
    let _ = basedirs;
    args.to_vec()
}

/// The `-Wp,...` and `-Xpreprocessor <arg>` arguments of `args`. They are not in the key of
/// sccache, so with [`DefinesInKey::AsWritten`] they go into it as written: a `-Wp,-D` value can
/// reach the object as a `-D` value can.
pub(crate) fn preprocessor_key_args(args: &ParsedArguments) -> Vec<OsString> {
    let _ = args;
    Vec::new()
}

/// True when a basedir spelling (without its trailing slash) is anywhere in `text` outside a
/// line marker. A `#pragma` line counts, and so does a match with no boundary before it.
fn text_names_basedir(text: &[u8], basedirs: &[Vec<u8>]) -> bool {
    let _ = (text, basedirs, Language::C);
    false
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
        let want = os(&[
            "-DX=\"/a\"",
            "-DY=/b",
            "-DZ=\"\"",
            "-UW",
            "-DOTHER=\"/root/px/a\"",
            "-DPLAIN=1",
            "-I/root/p/include",
            "-Xclang",
            "-DQ=\"/root/p/q\"",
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
            &["-include-pch", "pre.pch"],
            &["-Xclang", "-emit-pch"],
            &["-fpch-preprocess"],
            &["-Wp,-DY=1"],
            &["-Xpreprocessor", "-DY=1"],
            &["-Xclang", "-fno-validate-pch"],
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
