//! Option P: the same-length path swap, opt-in.
//!
//! The program that links sccache (slicecache) puts a spelling A of the project root, padded to
//! a fixed length, into the `-D` values that the user listed, and gives A and a check spelling
//! Bp of the same length in [`VARIABLE`]. Here A becomes a placeholder P of the same length in
//! the text and the arguments of the key, so each folder gets the same key. On a miss a check
//! compile with Bp runs beside the compile. The entry is shared only when both objects are the
//! same after each spelling becomes P, with the same number of copies, and no other form of the
//! path is in the object. Then a hit puts this folder's A back. Else the entry is bound to its
//! folder, and other folders go to a key of their own.
//!
//! The known risk: a value folded from the path (`ROOT[i] == 'z'`) that gives the same result
//! for A and Bp, but not in another folder, is not found. This is why P is opt-in.

use crate::cache::{CacheRead, CacheWrite, FileObjectSource};
use crate::compiler::c::{CCompilerKind, ParsedArguments};
use crate::errors::*;
use crate::util::Digest;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// The variable that the hook sets: A, a newline, then Bp.
pub const VARIABLE: &str = "SCCACHE_C_PATH_SWAP";
/// The scheme of the key and of the records. Change it when the swap changes.
const SCHEME: &[u8] = b"path-swap-1";
/// The record of a shared entry: the scheme, then each output with its number of copies of P.
const SHARED: &str = "sccache-path-swap";
/// The record of an entry that is bound to its folder: the A of that folder.
const FOLDER: &str = "sccache-path-swap-folder";
/// The outputs that a shared entry may hold.
const OUTPUTS: [&str; 2] = ["obj", "d"];
/// The shortest spelling that the swap takes.
const MIN_LENGTH: usize = 32;

/// What the hook asks for: the spelling A in the arguments, and the check spelling Bp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub spelling: Vec<u8>,
    pub check: Vec<u8>,
}

/// The request in `env_vars`, or `None` when there is none or it does not fit.
pub fn request(env_vars: &[(OsString, OsString)]) -> Option<Request> {
    let _ = env_vars;
    None
}

/// True when `a` and `b` are absolute spellings of the same length, at least [`MIN_LENGTH`],
/// that differ at every byte after the first. Then a byte folded from the path differs between
/// the compile and the check compile.
pub fn spellings_fit(a: &[u8], b: &[u8]) -> bool {
    let _ = (a, b);
    false
}

/// The placeholder of length `len` that takes the place of A and of Bp.
pub fn placeholder(len: usize) -> Vec<u8> {
    vec![b'/'; len]
}

/// What [`accept`] looks at.
pub(crate) struct Compile<'a> {
    pub args: &'a ParsedArguments,
    pub kind: CCompilerKind,
    pub rewrite_includes_only: bool,
    pub may_dist: bool,
    pub cwd: &'a Path,
    /// The preprocessed text.
    pub text: &'a [u8],
    pub basedirs: &'a [Vec<u8>],
}

/// The swap for `compile`, or why it does not apply. A refusal gives the key of the arguments as
/// they are, which holds A, so the key is per folder.
pub(crate) fn accept(
    request: &Request,
    compile: &Compile<'_>,
) -> std::result::Result<PathSwap, &'static str> {
    let _ = (request, compile);
    Err("not built")
}

/// The number of copies of P in each output of a shared entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counts(pub Vec<(String, usize)>);

impl Counts {
    fn record(&self) -> Vec<u8> {
        Vec::new()
    }

    fn parse(record: &[u8]) -> Option<Counts> {
        let _ = record;
        None
    }

    fn of(&self, key: &str) -> Option<usize> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, n)| *n)
    }
}

/// An accepted swap.
#[derive(Debug, Clone)]
pub struct PathSwap {
    spelling: Vec<u8>,
    check: Vec<u8>,
    placeholder: Vec<u8>,
    /// The basedirs without a trailing separator: none may stay in a shared object.
    basedirs: Vec<Vec<u8>>,
    /// The prefix of log lines.
    prefix: String,
}

impl PathSwap {
    /// What goes into the key: the scheme and the length.
    pub fn scheme(&self) -> Vec<u8> {
        Vec::new()
    }

    /// `bytes` with A replaced by P.
    pub fn normalize(&self, bytes: &[u8]) -> Vec<u8> {
        bytes.to_vec()
    }

    /// `args` with A replaced by P: the arguments of the key.
    pub fn key_args(&self, args: &[OsString]) -> Vec<OsString> {
        args.to_vec()
    }

    /// `args` with A replaced by Bp: the arguments of the check compile.
    pub fn check_args(&self, args: &[OsString]) -> Vec<OsString> {
        args.to_vec()
    }

    /// The key of this folder, for an entry that is bound to another folder.
    pub fn own_key(&self, key: &str) -> String {
        key.to_owned()
    }

    /// Whether the entry is bound to another folder.
    pub fn elsewhere(&self, entry: &mut CacheRead) -> bool {
        let _ = entry;
        false
    }

    /// Whether the objects of a compile may be shared, given the check object. `outputs` are
    /// the outputs of the compile by key, `check` the object of the check compile (`None` when
    /// it failed). Returns the number of copies of A in each output, or why not.
    pub fn judge(
        &self,
        outputs: &[(String, Vec<u8>)],
        check: Option<&[u8]>,
    ) -> std::result::Result<Counts, &'static str> {
        let _ = (outputs, check);
        Err("not built")
    }

    /// `bytes` of a shared entry with P replaced by this folder's A, or `None` when the number
    /// of copies is not `count`.
    pub fn restore_bytes(&self, bytes: &[u8], count: usize) -> Option<Vec<u8>> {
        let _ = (bytes, count);
        None
    }

    /// Text of a shared entry (stdout, stderr) with P replaced by this folder's A.
    pub fn restore_text(&self, bytes: &[u8]) -> Vec<u8> {
        bytes.to_vec()
    }

    /// The entry of a compile: shared (outputs, stdout and stderr normalized, and the record of
    /// the counts) when [`judge`](Self::judge) says so and the entry is not `folder_bound`, else
    /// the outputs as they are and the record of this folder.
    #[allow(clippy::too_many_arguments)]
    pub async fn entry(
        &self,
        outputs: Vec<FileObjectSource>,
        check: Option<PathBuf>,
        folder_bound: bool,
        stdout: &[u8],
        stderr: &[u8],
        plain: bool,
        pool: &tokio::runtime::Handle,
    ) -> Result<CacheWrite> {
        let _ = (check, folder_bound, stdout, stderr);
        let mut entry = CacheWrite::from_objects(outputs, plain, pool).await?;
        entry.put_stdout(stdout)?;
        entry.put_stderr(stderr)?;
        Ok(entry)
    }

    /// Put this folder's A into the outputs that a shared entry wrote. False when an output
    /// does not hold the recorded number of copies; then the outputs are removed.
    pub async fn restore(
        &self,
        counts: Counts,
        outputs: Vec<FileObjectSource>,
        pool: &tokio::runtime::Handle,
    ) -> Result<bool> {
        let _ = (counts, outputs, pool);
        Ok(false)
    }

    /// Make Bp a link to the folder of A, for the check compile. The link goes away with the
    /// returned value.
    pub fn link(&self) -> Result<CheckLink> {
        bail!("not built")
    }
}

/// The counts of a shared entry, or `None` when the entry is not shared.
pub fn shared_counts(entry: &mut CacheRead) -> Option<Counts> {
    let _ = entry;
    None
}

/// The link of the check spelling. Dropping it removes the link.
pub struct CheckLink(PathBuf);

impl Drop for CheckLink {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::compiler::{CompilerArguments, clang, gcc};
    use std::io::Cursor;

    const L: usize = 48;
    const ROOT: &str = "/root/p";

    /// A: the root padded in front with `/.`. Bp: `/` and then bytes that differ from A.
    fn spellings_of(root: &str) -> (String, String) {
        let pad = L - root.len();
        let a = format!("{}{}{root}", "/.".repeat(pad / 2), "/".repeat(pad % 2));
        let b: String = std::iter::once('/')
            .chain(a.bytes().skip(1).map(|c| if c == b'x' { 'z' } else { 'x' }))
            .collect();
        (a, b)
    }

    fn a() -> String {
        spellings_of(ROOT).0
    }

    fn bp() -> String {
        spellings_of(ROOT).1
    }

    fn request_of(root: &str) -> Request {
        let (a, b) = spellings_of(root);
        Request {
            spelling: a.into_bytes(),
            check: b.into_bytes(),
        }
    }

    fn os(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    fn parse(args: &[String]) -> ParsedArguments {
        let args: Vec<OsString> = args.iter().map(OsString::from).collect();
        let info = (&gcc::ARGS[..], &clang::ARGS[..]);
        let cwd = Path::new("/nowhere");
        match gcc::parse_arguments(&args, cwd, info, false, CCompilerKind::Clang) {
            CompilerArguments::Ok(parsed) => parsed,
            other => panic!("{args:?} does not parse: {other:?}"),
        }
    }

    fn basedirs() -> Vec<Vec<u8>> {
        vec![b"/root/p/".to_vec(), b"/private/root/p/".to_vec()]
    }

    /// A compile line of the hook: the define with A, the map of A last.
    fn line(extra: &[&str]) -> Vec<String> {
        let mut args: Vec<String> = ["-c", "w.c", "-o", "w.o"].map(String::from).to_vec();
        args.push(format!("-DDATA=\"{}/data\"", a()));
        args.extend(extra.iter().map(|s| s.to_string()));
        args.push(format!("-ffile-prefix-map={}=.", a()));
        args
    }

    fn text_using_a() -> String {
        format!(
            "# 1 \"/root/p/w.c\"\nconst char *d(void) {{ return \"{}/data\"; }}\n",
            a()
        )
    }

    fn accept_on(
        args: &[String],
        text: &str,
        kind: CCompilerKind,
    ) -> std::result::Result<PathSwap, &'static str> {
        let parsed = parse(args);
        let basedirs = basedirs();
        accept(
            &request_of(ROOT),
            &Compile {
                args: &parsed,
                kind,
                rewrite_includes_only: false,
                may_dist: false,
                cwd: Path::new("/nowhere"),
                text: text.as_bytes(),
                basedirs: &basedirs,
            },
        )
    }

    fn swap() -> PathSwap {
        accept_on(&line(&[]), &text_using_a(), CCompilerKind::Clang).expect("accepted")
    }

    fn count(haystack: &[u8], needle: &[u8]) -> usize {
        memchr::memmem::find_iter(haystack, needle).count()
    }

    #[test]
    fn a_request_holds_a_and_bp_on_two_lines() {
        let var = |value: String| vec![(OsString::from(VARIABLE), OsString::from(value))];
        assert_eq!(
            request(&var(format!("{}\n{}", a(), bp()))),
            Some(request_of(ROOT))
        );
        assert_eq!(request(&[]), None);
        assert_eq!(request(&var(a())), None, "one line");
        assert_eq!(
            request(&var(format!("{}\n{}x", a(), bp()))),
            None,
            "lengths"
        );
        assert_eq!(
            request(&var(format!("{}\n{}", a(), a()))),
            None,
            "same bytes"
        );
    }

    #[test]
    fn spellings_fit_only_when_they_differ_at_every_byte_after_the_first() {
        assert!(spellings_fit(a().as_bytes(), bp().as_bytes()));
        let mut same_at_5 = bp().into_bytes();
        same_at_5[5] = a().as_bytes()[5];
        assert!(!spellings_fit(a().as_bytes(), &same_at_5));
        assert!(!spellings_fit(a().as_bytes(), &bp().as_bytes()[1..]));
        assert!(!spellings_fit(b"/.root", b"/xxxxx"), "too short");
        assert!(
            !spellings_fit(&a().as_bytes()[1..], &bp().as_bytes()[1..]),
            "relative"
        );
    }

    #[test]
    fn the_placeholder_has_the_length_and_starts_with_a_slash() {
        for len in [MIN_LENGTH, 200] {
            let p = placeholder(len);
            assert_eq!(p.len(), len);
            assert_eq!(p[0], b'/');
            assert!(p[1..].iter().all(|&b| b != b'/' && b != b'.'));
        }
    }

    #[test]
    fn an_accepted_swap_puts_p_in_the_text_and_in_each_key_argument() {
        let swap = swap();
        let p = placeholder(L);
        let text = swap.normalize(text_using_a().as_bytes());
        assert_eq!(count(&text, &p), 1);
        assert_eq!(count(&text, a().as_bytes()), 0);
        let args = swap.key_args(&os(&line(&[])
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()));
        let p = String::from_utf8(p).unwrap();
        assert!(args.contains(&OsString::from(format!("-DDATA=\"{p}/data\""))));
        assert!(args.contains(&OsString::from(format!("-ffile-prefix-map={p}=."))));
        let check = swap.check_args(&args_with_a());
        assert!(check.contains(&OsString::from(format!("-ffile-prefix-map={}=.", bp()))));
        assert!(swap.scheme().ends_with(b"48"));
        assert!(swap.scheme().starts_with(SCHEME));
    }

    fn args_with_a() -> Vec<OsString> {
        line(&[]).iter().map(OsString::from).collect()
    }

    #[test]
    fn accept_refuses_each_guard() {
        let text = text_using_a();
        let flags: &[&[&str]] = &[
            &["-flto"],
            &["-flto=thin"],
            &["-ffat-lto-objects"],
            &["-fembed-bitcode"],
            &["-g3"],
            &["-ggdb3"],
            &["-fdebug-macro"],
            &["-gz"],
            &["-gz=zlib"],
            &["-gsplit-dwarf"],
            &["-Xclang", "-fno-pch-timestamp"],
            &["-frecord-gcc-switches"],
            &["-grecord-command-line"],
        ];
        for flag in flags {
            let r = accept_on(&line(flag), &text, CCompilerKind::Clang);
            assert!(r.is_err(), "{flag:?}");
        }
        assert!(accept_on(&line(&["-gz=none"]), &text, CCompilerKind::Clang).is_ok());
        assert!(accept_on(&line(&[]), &text, CCompilerKind::Msvc).is_err());
        // The text holds the placeholder already.
        let p = String::from_utf8(placeholder(L)).unwrap();
        let with_p = format!("{text}const char *q = \"{p}\";\n");
        assert!(accept_on(&line(&[]), &with_p, CCompilerKind::Clang).is_err());
        // An argument holds the placeholder.
        let arg = format!("-DQ=\"{p}\"");
        assert!(accept_on(&line(&[&arg]), &text, CCompilerKind::Clang).is_err());
        // A raw root is left in the text after the swap.
        let raw = format!("{text}const char *r = \"/root/p/x\";\n");
        assert!(accept_on(&line(&[]), &raw, CCompilerKind::Clang).is_err());
        // No argument holds A.
        let none = ["-c", "w.c", "-o", "w.o"].map(String::from).to_vec();
        assert!(accept_on(&none, &text, CCompilerKind::Clang).is_err());
        // A raw root in a line marker is no data of the program.
        let marker = format!("# 1 \"/root/p/x.h\"\n{text}");
        assert!(accept_on(&line(&[]), &marker, CCompilerKind::Clang).is_ok());
    }

    #[test]
    fn accept_refuses_a_distributed_or_rewrite_only_compile() {
        let parsed = parse(&line(&[]));
        let basedirs = basedirs();
        let text = text_using_a();
        for (dist, rewrite) in [(true, false), (false, true)] {
            let r = accept(
                &request_of(ROOT),
                &Compile {
                    args: &parsed,
                    kind: CCompilerKind::Gcc,
                    rewrite_includes_only: rewrite,
                    may_dist: dist,
                    cwd: Path::new("/nowhere"),
                    text: text.as_bytes(),
                    basedirs: &basedirs,
                },
            );
            assert!(r.is_err(), "dist {dist}, rewrite {rewrite}");
        }
    }

    /// An object that holds `spelling` `n` times between other bytes.
    fn object(spelling: &str, n: usize) -> Vec<u8> {
        let mut o = b"\x7fELF-ish header ".to_vec();
        for i in 0..n {
            o.extend_from_slice(spelling.as_bytes());
            o.extend_from_slice(format!("/data{i}\0").as_bytes());
        }
        o.extend_from_slice(b" trailer");
        o
    }

    fn obj(bytes: Vec<u8>) -> Vec<(String, Vec<u8>)> {
        vec![("obj".to_owned(), bytes)]
    }

    #[test]
    fn judge_shares_objects_that_are_equal_after_the_swap() {
        let swap = swap();
        let counts = swap.judge(&obj(object(&a(), 2)), Some(&object(&bp(), 2)));
        assert_eq!(counts, Ok(Counts(vec![("obj".to_owned(), 2)])));
        // A dependency file is normalized, and not compared.
        let outputs = vec![
            ("obj".to_owned(), object(&a(), 1)),
            (
                "d".to_owned(),
                format!("w.o: {}/x.h /root/p/w.c\n", a()).into_bytes(),
            ),
        ];
        let counts = swap.judge(&outputs, Some(&object(&bp(), 1)));
        let want = Counts(vec![("obj".to_owned(), 1), ("d".to_owned(), 1)]);
        assert_eq!(counts, Ok(want));
        // No copy at all, and equal: the object does not depend on the path.
        assert!(
            swap.judge(&obj(object(&a(), 0)), Some(&object(&bp(), 0)))
                .is_ok()
        );
    }

    #[test]
    fn judge_refuses_each_doubt() {
        let swap = swap();
        let wide =
            |s: &str, f: fn(u16) -> [u8; 2]| -> Vec<u8> { s.encode_utf16().flat_map(f).collect() };
        let wide32 =
            |s: &str| -> Vec<u8> { s.chars().flat_map(|c| (c as u32).to_le_bytes()).collect() };
        let with = |extra: &[u8]| {
            let mut o = object(&a(), 1);
            o.extend_from_slice(extra);
            o
        };
        let check = object(&bp(), 1);
        let cases: Vec<(&str, Vec<u8>, Option<Vec<u8>>)> = vec![
            ("no check object", object(&a(), 1), None),
            ("count", object(&a(), 2), Some(object(&bp(), 1))),
            (
                "folded value",
                with(b"7"),
                Some({
                    let mut c = check.clone();
                    c.extend_from_slice(b"3");
                    c
                }),
            ),
            (
                "utf-16le of A",
                with(&wide(&a(), u16::to_le_bytes)),
                Some(check.clone()),
            ),
            (
                "utf-16be of A",
                with(&wide(&a(), u16::to_be_bytes)),
                Some(check.clone()),
            ),
            (
                "utf-32le of a basedir",
                with(&wide32(ROOT)),
                Some(check.clone()),
            ),
            (
                "raw root",
                with(b"/root/p/x"),
                Some({
                    let mut c = check.clone();
                    c.extend_from_slice(b"/root/p/x");
                    c
                }),
            ),
            (
                "bitcode",
                [b"BC\xC0\xDE".as_slice(), &object(&a(), 1)].concat(),
                Some([b"BC\xC0\xDE".as_slice(), &check].concat()),
            ),
            (
                "gcc lto",
                with(b".gnu.lto_main"),
                Some({
                    let mut c = check.clone();
                    c.extend_from_slice(b".gnu.lto_main");
                    c
                }),
            ),
        ];
        for (why, o, c) in cases {
            assert!(swap.judge(&obj(o), c.as_deref()).is_err(), "{why}");
        }
        // An output other than the object and the dependency file.
        let outputs = vec![
            ("obj".to_owned(), object(&a(), 1)),
            ("dwo".to_owned(), object(&a(), 1)),
        ];
        assert!(swap.judge(&outputs, Some(&check)).is_err(), "dwo");
    }

    #[test]
    fn counts_go_through_the_record() {
        let counts = Counts(vec![("obj".to_owned(), 3), ("d".to_owned(), 0)]);
        assert_eq!(Counts::parse(&counts.record()), Some(counts.clone()));
        assert_eq!(counts.of("obj"), Some(3));
        assert_eq!(
            Counts::parse(b"path-swap-0\nobj 1\n"),
            None,
            "another scheme"
        );
        assert_eq!(Counts::parse(b""), None);
    }

    #[test]
    fn restore_puts_this_folder_back_and_checks_the_count() {
        let one = swap();
        let normalized = one.normalize(&object(&a(), 2));
        // The swap of another folder, of another root length.
        let two = accept_root("/root/a-longer-name");
        let a2 = spellings_of("/root/a-longer-name").0;
        assert_eq!(two.restore_bytes(&normalized, 2), Some(object(&a2, 2)));
        assert_eq!(two.restore_bytes(&normalized, 1), None);
        assert_eq!(two.restore_bytes(&normalized, 3), None);
        let stderr = one.normalize(format!("warning in {}/x.h\n", a()).as_bytes());
        assert_eq!(
            two.restore_text(&stderr),
            format!("warning in {a2}/x.h\n").into_bytes()
        );
    }

    fn line_of(root: &str) -> Vec<String> {
        let a = spellings_of(root).0;
        let mut args: Vec<String> = ["-c", "w.c", "-o", "w.o"].map(String::from).to_vec();
        args.push(format!("-DDATA=\"{a}/data\""));
        args.push(format!("-ffile-prefix-map={a}=."));
        args
    }

    fn text_of(root: &str) -> String {
        let a = spellings_of(root).0;
        format!("const char *d(void) {{ return \"{a}/data\"; }}\n")
    }

    fn accept_root(root: &str) -> PathSwap {
        let parsed = parse(&line_of(root));
        let basedirs = vec![format!("{root}/").into_bytes()];
        let text = text_of(root);
        accept(
            &request_of(root),
            &Compile {
                args: &parsed,
                kind: CCompilerKind::Gcc,
                rewrite_includes_only: false,
                may_dist: false,
                cwd: Path::new("/nowhere"),
                text: text.as_bytes(),
                basedirs: &basedirs,
            },
        )
        .expect("accepted")
    }

    #[test]
    fn each_folder_has_its_own_key_for_a_bound_entry() {
        let (one, two) = (accept_root("/root/one"), accept_root("/root/two"));
        assert_ne!(one.own_key("k"), two.own_key("k"));
        assert_ne!(one.own_key("k"), "k");
        // The key of the swap is the same in each folder of a root of any length.
        assert_eq!(one.scheme(), accept_root("/root/a-longer-name").scheme());
    }

    fn read(entry: CacheWrite) -> CacheRead {
        CacheRead::from(Cursor::new(entry.finish().unwrap())).unwrap()
    }

    #[test]
    fn entries_are_shared_or_bound_to_their_folder() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let dir = tempfile::tempdir().unwrap();
        let one = swap();
        let object_path = dir.path().join("w.o");
        let check_path = dir.path().join("check.o");
        std::fs::write(&object_path, object(&a(), 2)).unwrap();
        std::fs::write(&check_path, object(&bp(), 2)).unwrap();
        let outputs = || {
            vec![FileObjectSource {
                key: "obj".to_owned(),
                path: object_path.clone(),
                optional: false,
            }]
        };
        let stderr = format!("note: {}/data\n", a());
        let shared = runtime
            .block_on(one.entry(
                outputs(),
                Some(check_path.clone()),
                false,
                b"",
                stderr.as_bytes(),
                false,
                &pool,
            ))
            .unwrap();
        let mut shared = read(shared);
        assert_eq!(
            shared_counts(&mut shared),
            Some(Counts(vec![("obj".to_owned(), 2)]))
        );
        assert!(!one.elsewhere(&mut shared));
        let mut stored = Vec::new();
        shared.get_object("obj", &mut stored).unwrap();
        assert_eq!(stored, one.normalize(&object(&a(), 2)));
        assert_eq!(shared.get_stderr(), one.normalize(stderr.as_bytes()));
        // The disk keeps A.
        assert_eq!(std::fs::read(&object_path).unwrap(), object(&a(), 2));

        // No check object: bound to this folder, as it is.
        for (check, bound) in [(None, false), (Some(check_path.clone()), true)] {
            let entry = runtime
                .block_on(one.entry(outputs(), check, bound, b"", b"", false, &pool))
                .unwrap();
            let mut entry = read(entry);
            assert_eq!(shared_counts(&mut entry), None);
            assert!(!one.elsewhere(&mut entry));
            let other = accept_root("/root/other-folder");
            assert!(other.elsewhere(&mut entry));
            let mut stored = Vec::new();
            entry.get_object("obj", &mut stored).unwrap();
            assert_eq!(stored, object(&a(), 2));
        }
    }

    #[test]
    fn restore_rewrites_the_outputs_or_removes_them() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let dir = tempfile::tempdir().unwrap();
        let one = swap();
        let path = dir.path().join("w.o");
        let outputs = || {
            vec![FileObjectSource {
                key: "obj".to_owned(),
                path: path.clone(),
                optional: false,
            }]
        };
        let normalized = one.normalize(&object(&a(), 2));
        std::fs::write(&path, &normalized).unwrap();
        let counts = Counts(vec![("obj".to_owned(), 2)]);
        assert!(
            runtime
                .block_on(one.restore(counts, outputs(), &pool))
                .unwrap()
        );
        assert_eq!(std::fs::read(&path).unwrap(), object(&a(), 2));
        std::fs::write(&path, &normalized).unwrap();
        let wrong = Counts(vec![("obj".to_owned(), 1)]);
        assert!(
            !runtime
                .block_on(one.restore(wrong, outputs(), &pool))
                .unwrap()
        );
        assert!(!path.exists());
    }

    #[test]
    fn the_check_link_names_the_folder_of_a_and_goes_away() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap().join("proj");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("data.txt"), "x").unwrap();
        let root = root.to_str().unwrap().to_owned();
        // A names the root through `/.`; Bp is a link in a folder that does not exist yet.
        let a = format!("/./.{root}");
        let b = format!("{}/links/qqqq", dir.path().display());
        let len = a.len();
        let swap = PathSwap {
            spelling: a.into_bytes(),
            check: b.clone().into_bytes(),
            placeholder: placeholder(len),
            basedirs: vec![],
            prefix: String::new(),
        };
        let link = swap.link().unwrap();
        assert_eq!(
            std::fs::read_to_string(format!("{b}/data.txt")).unwrap(),
            "x"
        );
        drop(link);
        assert!(std::fs::symlink_metadata(&b).is_err());
    }
}
