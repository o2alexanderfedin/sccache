//! Caching of programs that rustc links.
//!
//! The arguments of rustc do not name all files that the linker reads. But the linker of macOS
//! reports them, also the places where it looked and found nothing. The report goes into the
//! cache entry, and the entry is a hit only while all of it is still true.

use crate::cache::{CacheRead, CacheWrite, FileObjectSource};
use crate::errors::*;
use crate::util::{Digest, env_var_name_matches};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

/// The client must set this variable to `1`.
const SWITCH: &str = "SCCACHE_CACHE_LINKED";

/// The object of a cache entry that holds the [`Record`].
const RECORD: &str = "sccache-linked";

/// Variables that change what the linker does, apart from the files it reads.
const LINKER_ENV: &[&str] = &[
    "CCC_OVERRIDE_OPTIONS",
    "COMPILER_PATH",
    "DEVELOPER_DIR",
    "LD_DEAD_STRIP",
    "LIBRARY_PATH",
    "MACOSX_DEPLOYMENT_TARGET",
    "SDKROOT",
    "TOOLCHAINS",
    "ZERO_AR_DATE",
];

fn var<'a>(env: &'a [(OsString, OsString)], name: &str) -> Option<&'a OsStr> {
    env.iter()
        .find(|(k, _)| env_var_name_matches(k, name))
        .map(|(_, v)| v.as_os_str())
}

pub fn switched_on(env: &[(OsString, OsString)]) -> bool {
    var(env, SWITCH).is_some_and(|v| v == "1")
}

/// Such a link argument only puts its text into the program, and the key has all arguments.
pub fn is_rpath(link_arg: &str) -> bool {
    let path = link_arg.strip_prefix("-Wl,-rpath,");
    path.is_some_and(|path| !path.is_empty() && !path.contains(','))
}

/// What identifies the linker, or `None` if this is not the linker of macOS, which is the only
/// one whose report we know.
pub fn linker_identity(env: &[(OsString, OsString)]) -> Option<String> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let cc = std::env::split_paths(var(env, "PATH")?)
        .map(|dir| dir.join("cc"))
        .find(|cc| cc.is_file())?;
    if cc != Path::new("/usr/bin/cc") {
        return None;
    }
    let developer = match var(env, "DEVELOPER_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => fs::read_link("/var/db/xcode_select_link")
            .ok()
            .or_else(|| {
                [
                    "/Applications/Xcode.app/Contents/Developer",
                    "/Library/Developer/CommandLineTools",
                ]
                .iter()
                .map(PathBuf::from)
                .find(|dir| dir.is_dir())
            })?,
    };
    let first = |places: [&str; 2]| {
        let mut places = places.iter().map(|place| developer.join(place));
        places.find(|place| place.exists())
    };
    // Not by `ld`: Xcode has another one in `usr/bin`, which is not the linker.
    let tools = first([
        "usr/bin/clang",
        "Toolchains/XcodeDefault.xctoolchain/usr/bin/clang",
    ])?;
    let mut m = Digest::new();
    for tool in ["ld", "clang", "strip"] {
        let tool = tools.with_file_name(tool);
        let meta = fs::metadata(&tool).ok()?;
        m.update(format!("{tool:?} {} {:?}", meta.len(), meta.modified().ok()?).as_bytes());
    }
    let sdk = match var(env, "SDKROOT") {
        Some(sdk) => PathBuf::from(sdk),
        None => first([
            "SDKs/MacOSX.sdk",
            "Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
        ])?,
    };
    m.update(&fs::read(sdk.join("SDKSettings.json")).ok()?);
    for name in LINKER_ENV {
        m.update(format!("{name} {:?}", var(env, name)).as_bytes());
    }
    Some(m.finish())
}

/// What must stay true for a linked program to be right. A path in the folder of the build or in
/// its Cargo build root is kept relative: its first part names that place (see [`Places`]), so
/// the record holds in each folder that builds the program, as the key does.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
struct Record {
    /// Files that the linker read, with their hashes.
    inputs: Vec<(PathBuf, String)>,
    /// Places where the linker found no file.
    absent: Vec<PathBuf>,
    /// Names of object files that stay next to the program, because they hold its debug info.
    objects: Vec<String>,
}

/// Gets the report of one link, and checks the reports in cache entries.
#[derive(Debug, Clone)]
pub struct LinkReport {
    file: Arc<tempfile::TempPath>,
    out_dir: PathBuf,
    /// The names of the object files of this crate start with it.
    prefix: String,
    /// The places of this build that a record names by role.
    places: Places,
    /// The other basedirs. The key does not hold them, so a record path in one of them proves
    /// nothing here.
    others: Vec<PathBuf>,
}

/// The places that a relative path of a record names: `0` is the basedir that holds the cwd of
/// the build, `1` is its Cargo build root. A role, not a place in the list of basedirs: with
/// two folders in `SCCACHE_BASEDIRS`, each folder checks its own files.
type Places = [Option<PathBuf>; 2];

impl LinkReport {
    /// `own` is the basedir that holds the cwd of the build, `root` its Cargo build root, and
    /// `basedirs` all basedirs of the key.
    pub fn new(
        out_dir: PathBuf,
        prefix: String,
        own: Option<&[u8]>,
        root: Option<&[u8]>,
        basedirs: &[Vec<u8>],
    ) -> Result<LinkReport> {
        let file = tempfile::Builder::new().prefix("sccache-link").tempfile()?;
        let places = [own.map(basedir_path), root.map(basedir_path)];
        let others = basedirs
            .iter()
            .map(|dir| basedir_path(dir))
            .filter(|dir| !places.contains(&Some(dir.clone())))
            .collect();
        Ok(LinkReport {
            file: Arc::new(file.into_temp_path()),
            out_dir,
            prefix,
            places,
            others,
        })
    }

    /// Arguments for rustc that make the linker write its report.
    pub fn arguments(&self) -> Vec<OsString> {
        let path: &Path = &self.file;
        ["-Xlinker", "-dependency_info", "-Xlinker"]
            .iter()
            .map(OsStr::new)
            .chain([path.as_os_str()])
            .flat_map(|arg| {
                let mut link_arg = OsString::from("link-arg=");
                link_arg.push(arg);
                [OsString::from("-C"), link_arg]
            })
            .collect()
    }

    /// Put the record and the object files into the entry, after the link.
    pub async fn put(
        self,
        mut entry: CacheWrite,
        pool: &tokio::runtime::Handle,
    ) -> Result<CacheWrite> {
        pool.spawn_blocking(move || {
            let record = self.record()?;
            for name in &record.objects {
                let mut object = fs::File::open(self.out_dir.join(name))?;
                entry.put_object(name, &mut object, None)?;
            }
            let record = serde_json::to_vec(&record)?;
            entry.put_object(RECORD, &mut record.as_slice(), None)?;
            Ok(entry)
        })
        .await?
    }

    /// The object files to restore, or `None` if the program in the entry can be wrong now.
    pub async fn check(
        self,
        mut entry: CacheRead,
        pool: &tokio::runtime::Handle,
    ) -> Result<Option<(CacheRead, Vec<FileObjectSource>)>> {
        pool.spawn_blocking(move || {
            let mut record = Vec::new();
            entry.get_object(RECORD, &mut record)?;
            let record: Record = serde_json::from_slice(&record)?;
            if let Some(changed) = record.first_change(&self.places, &self.others) {
                let here = resolve(changed, &self.places);
                debug!(
                    "{}: {} changed since the link",
                    self.prefix,
                    here.as_deref().unwrap_or(changed).display()
                );
                return Ok(None);
            }
            let mut objects = Vec::new();
            for name in record.objects {
                // The entry can come from another machine, so it must not choose other files.
                if !self.is_own_object(&name) {
                    bail!("the entry has a wrong object name: {name}");
                }
                objects.push(FileObjectSource {
                    path: self.out_dir.join(&name),
                    key: name,
                    optional: false,
                });
            }
            Ok(Some((entry, objects)))
        })
        .await?
    }

    fn is_own_object(&self, name: &str) -> bool {
        name.starts_with(&self.prefix) && name.ends_with(".o") && !name.contains(['/', '\\'])
    }

    fn record(&self) -> Result<Record> {
        let (read, absent) = parse_report(&fs::read(&*self.file)?)?;
        let real_out_dir = self.out_dir.canonicalize()?;
        // rustc makes these for one link: its object files, and a folder `rustcXXXXXX`.
        let own = |path: &Path| {
            let path = [&self.out_dir, &real_out_dir]
                .iter()
                .find_map(|dir| path.strip_prefix(dir).ok())?;
            let mut parts = path.components();
            let (Some(Component::Normal(first)), second) = (parts.next(), parts.next()) else {
                return None;
            };
            let first = first.to_str()?;
            match second {
                None if self.is_own_object(first) => Some(Some(first.to_owned())),
                Some(_) if first.starts_with("rustc") => Some(None),
                _ => None,
            }
        };
        let mut record = Record::default();
        for path in read {
            match own(&path) {
                Some(Some(name)) if self.out_dir.join(&name).exists() => record.objects.push(name),
                Some(_) => {}
                None if path.is_absolute() => {
                    let hash = file_hash(&path)?;
                    record.inputs.push((self.relative(path), hash));
                }
                None => bail!("the linker read {path:?}, which is not an absolute path"),
            }
        }
        for path in absent {
            if own(&path).is_none() {
                record.absent.push(self.relative(path));
            }
        }
        if record.inputs.is_empty() {
            bail!("the linker reported no files");
        }
        Ok(record)
    }

    /// `path` relative to the longest place that holds it, after the number of that place. The
    /// longest, as the key strips the longest basedir: the build root is often in the project.
    fn relative(&self, path: PathBuf) -> PathBuf {
        let places = self.places.iter().enumerate();
        let holds = places.filter_map(|(n, dir)| {
            let dir = dir.as_ref()?;
            Some((n, dir.as_os_str().len(), path.strip_prefix(dir).ok()?))
        });
        let found = holds
            .max_by_key(|(_, len, _)| *len)
            .map(|(n, _, rest)| (n, rest));
        match found {
            Some((n, rest)) if !rest.as_os_str().is_empty() => Path::new(&n.to_string()).join(rest),
            _ => path,
        }
    }
}

/// A basedir as a path, without its last `/`.
fn basedir_path(dir: &[u8]) -> PathBuf {
    let dir = dir.strip_suffix(b"/").unwrap_or(dir);
    // SAFETY: the bytes come from an `OsStr` or a `str`, cut after an ASCII `/`.
    PathBuf::from(unsafe { OsStr::from_encoded_bytes_unchecked(dir) })
}

/// The path that `path` of a record names here. A relative path starts with the number of a
/// place, then has plain parts only; anything else names no file here (`None`).
fn resolve(path: &Path, basedirs: &[Option<PathBuf>]) -> Option<PathBuf> {
    if path.is_absolute() {
        return Some(path.to_owned());
    }
    let mut parts = path.components();
    let Some(Component::Normal(n)) = parts.next() else {
        return None;
    };
    let dir = basedirs.get(n.to_str()?.parse::<usize>().ok()?)?.as_ref()?;
    let rest = parts.as_path();
    let plain = rest
        .components()
        .all(|part| matches!(part, Component::Normal(_)));
    (plain && !rest.as_os_str().is_empty()).then(|| dir.join(rest))
}

impl Record {
    /// The first path of the record that is not true here. A path that names no file here, or
    /// that the record keeps absolute in one of the `others` basedirs and not in a place of this
    /// build, counts as changed: the key does not hold it.
    fn first_change<'a>(
        &'a self,
        basedirs: &[Option<PathBuf>],
        others: &[PathBuf],
    ) -> Option<&'a Path> {
        let ours = |path: &Path| basedirs.iter().flatten().any(|dir| path.starts_with(dir));
        let foreign = |path: &Path| others.iter().any(|dir| path.starts_with(dir)) && !ours(path);
        let here = |path: &PathBuf| resolve(path, basedirs).filter(|_| !foreign(path));
        let appeared = self
            .absent
            .iter()
            .find(|path| here(path).is_none_or(|path| path.exists()));
        let changed = || {
            let mut inputs = self.inputs.iter();
            let differs = |(path, hash): &&(PathBuf, String)| {
                here(path).is_none_or(|path| file_hash(&path).map_or(true, |now| now != *hash))
            };
            inputs.find(differs).map(|(path, _)| path)
        };
        appeared.or_else(changed).map(PathBuf::as_path)
    }
}

/// Files that the linker read, and places where it found none. The report is a list of one byte
/// for the kind, then text that ends with a zero byte.
fn parse_report(report: &[u8]) -> Result<(BTreeSet<PathBuf>, BTreeSet<PathBuf>)> {
    let (mut read, mut absent) = (BTreeSet::new(), BTreeSet::new());
    let mut rest = report;
    while let Some((kind, tail)) = rest.split_first() {
        let end = tail.iter().position(|b| *b == 0);
        let end = end.context("the report of the linker is cut off")?;
        let path = || Ok::<_, Error>(PathBuf::from(std::str::from_utf8(&tail[..end])?));
        match kind {
            0x00 | 0x40 => {} // the version of the linker, and the program it wrote
            0x10 => drop(read.insert(path()?)),
            0x11 => drop(absent.insert(path()?)),
            _ => bail!("the report of the linker has an unknown kind {kind:#x}"),
        }
        rest = &tail[end + 1..];
    }
    // It can look for a file again after it found it.
    let absent = absent.difference(&read).cloned().collect();
    Ok((read, absent))
}

/// Identifies one state of a file.
#[cfg(unix)]
type Stamp = [i64; 7];

#[cfg(unix)]
fn stamp(path: &Path) -> Result<Stamp> {
    use std::os::unix::fs::MetadataExt;
    let m = fs::metadata(path)?;
    Ok([
        m.dev() as i64,
        m.ino() as i64,
        m.size() as i64,
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    ])
}

/// The last hash of a file. Who holds the lock hashes the file, and others wait for the result.
#[cfg(unix)]
type Known = Arc<Mutex<Option<(Stamp, String)>>>;

/// All programs of a build link mostly the same files at the same time, so each file is hashed
/// one time.
#[cfg(unix)]
fn file_hash(path: &Path) -> Result<String> {
    const MAX_KNOWN: usize = 50_000;
    static KNOWN: LazyLock<Mutex<HashMap<PathBuf, Known>>> = LazyLock::new(Default::default);
    let known = {
        let mut all = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        if all.len() >= MAX_KNOWN {
            all.clear();
        }
        all.entry(path.to_owned()).or_default().clone()
    };
    let mut known = known.lock().unwrap_or_else(|e| e.into_inner());

    let before = stamp(path)?;
    if let Some((stamp, hash)) = &*known
        && *stamp == before
    {
        return Ok(hash.clone());
    }
    let file = std::io::BufReader::with_capacity(1 << 20, fs::File::open(path)?);
    let hash = Digest::reader_sync(file)?;
    if stamp(path)? == before {
        *known = Some((before, hash.clone()));
    }
    Ok(hash)
}

#[cfg(not(unix))]
fn file_hash(path: &Path) -> Result<String> {
    Digest::reader_sync(fs::File::open(path)?)
}

#[cfg(test)]
mod test {
    use super::*;

    fn report(dir: &Path, records: &[(u8, PathBuf)]) -> LinkReport {
        let report = LinkReport::new(dir.to_owned(), "it-1.".to_owned(), None, None, &[]).unwrap();
        let mut bytes = b"\x00ld\x00".to_vec();
        for (kind, path) in records {
            bytes.push(*kind);
            bytes.extend(path.to_str().unwrap().bytes());
            bytes.push(0);
        }
        fs::write(&*report.file, bytes).unwrap();
        report
    }

    #[test]
    fn a_record_holds_until_a_file_changes_or_appears() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out");
        fs::create_dir(&out).unwrap();
        let (lib, gone) = (dir.path().join("a.rlib"), dir.path().join("b.rlib"));
        fs::write(&lib, "1").unwrap();
        fs::write(out.join("it-1.x.rcgu.o"), "o").unwrap();
        let records = [
            (0x10, lib.clone()),
            (0x10, out.join("it-1.x.rcgu.o")),
            (0x10, out.join("it-1.removed.rcgu.o")),
            (0x10, out.join("rustcAbC/symbols.o")),
            (0x11, gone.clone()),
            (0x11, lib.clone()),
            (0x40, out.join("it-1")),
        ];
        let record = report(&out, &records).record().unwrap();
        assert_eq!(record.objects, ["it-1.x.rcgu.o"]);
        assert_eq!(record.inputs.len(), 1);
        assert_eq!(record.absent, std::slice::from_ref(&gone));
        assert_eq!(record.first_change(&[], &[]), None);

        fs::write(&gone, "").unwrap();
        assert_eq!(record.first_change(&[], &[]), Some(gone.as_path()));
        fs::remove_file(&gone).unwrap();
        assert_eq!(record.first_change(&[], &[]), None);

        fs::write(&lib, "2").unwrap();
        assert_eq!(record.first_change(&[], &[]), Some(lib.as_path()));
        fs::remove_file(&lib).unwrap();
        assert_eq!(record.first_change(&[], &[]), Some(lib.as_path()));
    }

    #[test]
    fn a_record_in_a_basedir_holds_in_another_folder() {
        let dir = tempfile::tempdir().unwrap();
        let folder = |name: &str| {
            let base = dir.path().join(name);
            let out = base.join("target/debug/deps");
            fs::create_dir_all(&out).unwrap();
            fs::write(base.join("target/debug/deps/liba.rlib"), "1").unwrap();
            (base, out)
        };
        let ((a, out_a), (b, _)) = (folder("a"), folder("bb"));
        let outside = dir.path().join("libsys.a");
        fs::write(&outside, "s").unwrap();
        let basedir = |base: &Path| format!("{}/", base.display()).into_bytes();
        let mut report = report(
            &out_a,
            &[
                (0x10, out_a.join("liba.rlib")),
                (0x10, outside.clone()),
                (0x11, a.join("native/libn.a")),
            ],
        );
        report.places = [Some(basedir_path(&basedir(&a))), None];
        let record = report.record().unwrap();
        let deps = Path::new("0/target/debug/deps/liba.rlib");
        assert_eq!(record.inputs[0].0, deps);
        assert_eq!(record.inputs[1].0, outside);
        assert_eq!(record.absent, [Path::new("0/native/libn.a")]);
        // In folder b, the record checks the files of b.
        let in_b = [Some(basedir_path(&basedir(&b))), None];
        assert_eq!(record.first_change(&in_b, &[]), None);
        fs::write(b.join("target/debug/deps/liba.rlib"), "2").unwrap();
        assert_eq!(record.first_change(&in_b, &[]), Some(deps));
        fs::write(b.join("target/debug/deps/liba.rlib"), "1").unwrap();
        fs::create_dir_all(b.join("native")).unwrap();
        fs::write(b.join("native/libn.a"), "n").unwrap();
        assert!(record.first_change(&in_b, &[]).is_some());
        // With no basedir here, a relative path names no file: the record does not hold.
        assert!(record.first_change(&[], &[]).is_some());
        for path in ["1/x", "0/../x", "0", "x/y"] {
            assert_eq!(resolve(Path::new(path), &in_b), None, "{path}");
        }
    }

    /// The key strips the longest basedir, so the record names a path by the longest place: the
    /// build root in the project, not the project. A path in another basedir proves nothing.
    #[test]
    fn a_record_names_the_longest_place_and_refuses_other_basedirs() {
        let dir = tempfile::tempdir().unwrap();
        let (a, libs) = (dir.path().join("a"), dir.path().join("libs"));
        let out = a.join("target/debug/deps");
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(&libs).unwrap();
        fs::write(out.join("liba.rlib"), "1").unwrap();
        fs::write(libs.join("libn.a"), "n").unwrap();
        let mut report = report(
            &out,
            &[(0x10, out.join("liba.rlib")), (0x10, libs.join("libn.a"))],
        );
        report.places = [Some(a.clone()), Some(a.join("target"))];
        let record = report.record().unwrap();
        let deps = Path::new("1/debug/deps/liba.rlib");
        assert_eq!(record.inputs[0].0, deps);
        assert_eq!(record.first_change(&report.places, &[]), None);
        let input = libs.join("libn.a");
        let others = [libs.clone()];
        assert_eq!(
            record.first_change(&report.places, &others),
            Some(input.as_path())
        );
        // A basedir that holds the folder of the build refuses only what is outside it.
        let parent = [dir.path().to_owned()];
        assert_eq!(
            record.first_change(&report.places, &parent),
            Some(input.as_path())
        );
        fs::remove_file(&input).unwrap();
        let record = Record {
            inputs: record.inputs[..1].to_vec(),
            ..Record::default()
        };
        assert_eq!(record.first_change(&report.places, &parent), None);
    }

    #[test]
    fn a_report_that_is_not_complete_gives_no_record() {
        let dir = tempfile::tempdir().unwrap();
        assert!(report(dir.path(), &[]).record().is_err());
        assert!(
            report(dir.path(), &[(0x10, "a.o".into())])
                .record()
                .is_err()
        );
        assert!(
            report(dir.path(), &[(0x10, dir.path().join("no.a"))])
                .record()
                .is_err()
        );
        assert!(parse_report(b"\x10/cut").is_err());
        assert!(parse_report(b"\x77/unknown\x00").is_err());
    }

    #[test]
    fn only_a_plain_rpath_is_a_harmless_link_argument() {
        assert!(is_rpath("-Wl,-rpath,/usr/local/lib"));
        for arg in [
            "-Wl,-rpath,",
            "-Wl,-rpath,/a,-order_file,b",
            "-fuse-ld=lld",
            "-Wl,-rpath",
        ] {
            assert!(!is_rpath(arg), "{arg}");
        }
    }

    #[test]
    fn an_entry_cannot_choose_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let report = report(dir.path(), &[]);
        assert!(report.is_own_object("it-1.x.rcgu.o"));
        for name in ["it-1./../../x.o", "/x.o", "other.o", "it-1.x.sh"] {
            assert!(!report.is_own_object(name), "{name}");
        }
    }
}
