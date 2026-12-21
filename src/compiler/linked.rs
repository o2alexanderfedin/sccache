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

/// What must stay true for a linked program to be right.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
struct Record {
    /// Files that the linker read, with their hashes.
    inputs: Vec<(Place, String)>,
    /// Places where the linker found no file.
    absent: Vec<Place>,
    /// Names of object files that stay next to the program, because they hold its debug info.
    objects: Vec<String>,
}

/// A path in a [`Record`]. An entry can come from another folder, so a path in the program
/// folder is kept relative to it, and is checked in the program folder of the compile.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
enum Place {
    Absolute(PathBuf),
    InProgramFolder(PathBuf),
}

impl Place {
    /// The path in the program folder `folder`, or an error if the entry must not name it.
    fn resolve(&self, folder: Option<&Path>) -> Result<PathBuf> {
        match self {
            Place::Absolute(path) => Ok(path.clone()),
            // The entry can come from another machine, so it must not choose other files.
            Place::InProgramFolder(path) => {
                let mut parts = path.components();
                let normal = |part| matches!(part, Component::Normal(_));
                if path.as_os_str().is_empty() || !parts.all(normal) {
                    bail!("the record has a wrong path: {path:?}");
                }
                let folder = folder.context("the record is about a program folder")?;
                Ok(folder.join(path))
            }
        }
    }
}

/// Gets the report of one link, and checks the reports in cache entries.
#[derive(Debug, Clone)]
pub struct LinkReport {
    file: Arc<tempfile::TempPath>,
    out_dir: PathBuf,
    /// The names of the object files of this crate start with it.
    prefix: String,
    /// The folder that the debug map of the program is relative to, see
    /// [`super::folders::Folders::program_folder`].
    program_folder: Option<PathBuf>,
}

impl LinkReport {
    pub fn new(
        out_dir: PathBuf,
        prefix: String,
        program_folder: Option<PathBuf>,
    ) -> Result<LinkReport> {
        let file = tempfile::Builder::new().prefix("sccache-link").tempfile()?;
        Ok(LinkReport {
            file: Arc::new(file.into_temp_path()),
            out_dir,
            prefix,
            program_folder,
        })
    }

    /// Arguments for rustc that make the linker write its report, and with a program folder,
    /// make the paths of the debug map relative to it. Each is a separate `-Xlinker`, so a comma
    /// in the folder cannot split it.
    pub fn arguments(&self) -> Vec<OsString> {
        let path: &Path = &self.file;
        let oso_prefix = self.program_folder.as_ref().map(|folder| {
            let mut prefix = folder.as_os_str().to_owned();
            prefix.push("/");
            prefix
        });
        let oso_prefix = oso_prefix.iter().flat_map(|prefix| {
            ["-Xlinker", "-oso_prefix", "-Xlinker"]
                .map(OsStr::new)
                .into_iter()
                .chain([prefix.as_os_str()])
        });
        ["-Xlinker", "-dependency_info", "-Xlinker"]
            .iter()
            .map(OsStr::new)
            .chain([path.as_os_str()])
            .chain(oso_prefix)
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
            match record.first_change(self.program_folder.as_deref()) {
                Ok(None) => {}
                Ok(Some(changed)) => {
                    debug!(
                        "{}: {} changed since the link",
                        self.prefix,
                        changed.display()
                    );
                    return Ok(None);
                }
                Err(e) => {
                    debug!("{}: the record of the link is refused: {e}", self.prefix);
                    return Ok(None);
                }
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
        let folders = self.program_folder.as_ref().map(|folder| {
            let real = folder.canonicalize().ok();
            [Some(folder.clone()), real]
        });
        let place = |path: PathBuf| {
            let folders = folders.iter().flatten().flatten();
            let relative = folders
                .filter_map(|folder| path.strip_prefix(folder).ok())
                .next();
            match relative {
                Some(relative) => Place::InProgramFolder(relative.to_owned()),
                None => Place::Absolute(path),
            }
        };
        let mut record = Record::default();
        for path in read {
            match own(&path) {
                Some(Some(name)) if self.out_dir.join(&name).exists() => record.objects.push(name),
                Some(_) => {}
                None if path.is_absolute() => {
                    let hash = file_hash(&path)?;
                    record.inputs.push((place(path), hash));
                }
                None => bail!("the linker read {path:?}, which is not an absolute path"),
            }
        }
        for path in absent {
            if own(&path).is_none() {
                record.absent.push(place(path));
            }
        }
        if record.inputs.is_empty() {
            bail!("the linker reported no files");
        }
        Ok(record)
    }
}

impl Record {
    /// The first path that is not as at the link, with paths in the program folder `folder`.
    /// An error if the record names a path that it must not name.
    fn first_change(&self, folder: Option<&Path>) -> Result<Option<PathBuf>> {
        let absent = (self.absent.iter())
            .map(|p| p.resolve(folder))
            .collect::<Result<Vec<_>>>()?;
        let inputs = (self.inputs.iter())
            .map(|(p, hash)| Ok((p.resolve(folder)?, hash)))
            .collect::<Result<Vec<_>>>()?;
        if let Some(appeared) = absent.into_iter().find(|path| path.exists()) {
            return Ok(Some(appeared));
        }
        let differs =
            |(path, hash): &(PathBuf, &String)| file_hash(path).map_or(true, |now| now != **hash);
        Ok(inputs.into_iter().find(differs).map(|(path, _)| path))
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
        report_in(dir, None, records)
    }

    fn report_in(dir: &Path, folder: Option<&Path>, records: &[(u8, PathBuf)]) -> LinkReport {
        let folder = folder.map(Path::to_owned);
        let report = LinkReport::new(dir.to_owned(), "it-1.".to_owned(), folder).unwrap();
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
        assert_eq!(record.absent, [Place::Absolute(gone.clone())]);
        let change = || record.first_change(None).unwrap();
        assert_eq!(change(), None);

        fs::write(&gone, "").unwrap();
        assert_eq!(change(), Some(gone.clone()));
        fs::remove_file(&gone).unwrap();
        assert_eq!(change(), None);

        fs::write(&lib, "2").unwrap();
        assert_eq!(change(), Some(lib.clone()));
        fs::remove_file(&lib).unwrap();
        assert_eq!(change(), Some(lib.clone()));
    }

    /// A record made in folder P1 is checked against the files of the folder P2.
    #[test]
    fn a_record_in_a_program_folder_holds_in_another_folder() {
        let dir = tempfile::tempdir().unwrap();
        let (p1, p2) = (dir.path().join("p1"), dir.path().join("p2-longer"));
        let outside = dir.path().join("outside.a");
        fs::write(&outside, "o").unwrap();
        for p in [&p1, &p2] {
            fs::create_dir_all(p.join("target/deps")).unwrap();
            fs::write(p.join("target/deps/libone.rlib"), "1").unwrap();
            fs::write(p.join("target/deps/libtwo.rlib"), "2").unwrap();
        }
        // The linker can name a file through the folder as given or as canonicalized.
        let real = p1.canonicalize().unwrap();
        if cfg!(target_os = "macos") {
            let link = "the temporary folder has a symbolic link on macOS";
            assert_ne!(real, p1, "{link}");
        }
        let records = [
            (0x10, p1.join("target/deps/libone.rlib")),
            (0x10, real.join("target/deps/libtwo.rlib")),
            (0x10, outside.clone()),
            (0x11, p1.join("native/libnumber.a")),
        ];
        let out = p1.join("target/deps");
        let record = report_in(&out, Some(&p1), &records).record().unwrap();
        let relative = |path: &str| Place::InProgramFolder(path.into());
        let places: Vec<_> = record.inputs.iter().map(|(place, _)| place).collect();
        assert_eq!(places.len(), 3);
        for place in [
            relative("target/deps/libone.rlib"),
            relative("target/deps/libtwo.rlib"),
            Place::Absolute(outside.clone()),
        ] {
            assert!(places.contains(&&place), "{place:?} in {places:?}");
        }
        assert_eq!(record.absent, [relative("native/libnumber.a")]);
        // The record goes through the entry.
        let record: Record = serde_json::from_slice(&serde_json::to_vec(&record).unwrap()).unwrap();

        fs::remove_dir_all(&p1).unwrap();
        let change = || record.first_change(Some(&p2)).unwrap();
        assert_eq!(change(), None);
        fs::write(p2.join("target/deps/libtwo.rlib"), "changed").unwrap();
        assert_eq!(change(), Some(p2.join("target/deps/libtwo.rlib")));
        fs::write(p2.join("target/deps/libtwo.rlib"), "2").unwrap();
        assert_eq!(change(), None);
        fs::create_dir(p2.join("native")).unwrap();
        fs::write(p2.join("native/libnumber.a"), "").unwrap();
        assert_eq!(change(), Some(p2.join("native/libnumber.a")));
        // A compile with no program folder cannot check it.
        assert!(record.first_change(None).is_err());
    }

    /// An entry can come from another machine, so its record must not name files outside the
    /// program folder.
    #[test]
    fn a_record_cannot_leave_the_program_folder() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["../x", "a/../../x", "/etc/hosts", "./x", ""] {
            let record = Record {
                inputs: vec![(Place::InProgramFolder(path.into()), "h".into())],
                ..Record::default()
            };
            assert!(record.first_change(Some(dir.path())).is_err(), "{path}");
            let record = Record {
                absent: vec![Place::InProgramFolder(path.into())],
                ..Record::default()
            };
            assert!(record.first_change(Some(dir.path())).is_err(), "{path}");
        }
        // The old format, with bare paths, is no record.
        let old = r#"{"inputs":[["/a.rlib","h"]],"absent":["/b"],"objects":[]}"#;
        assert!(serde_json::from_str::<Record>(old).is_err());
    }

    #[test]
    fn the_debug_map_is_relative_only_with_a_program_folder() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("p");
        let has_prefix = |report: &LinkReport| {
            let arguments = report.arguments();
            let mut prefix = OsString::from("link-arg=");
            prefix.push(folder.as_os_str());
            prefix.push("/");
            let oso = arguments.iter().any(|a| a == "link-arg=-oso_prefix");
            assert_eq!(oso, arguments.contains(&prefix));
            oso
        };
        assert!(!has_prefix(&report(dir.path(), &[])));
        assert!(has_prefix(&report_in(dir.path(), Some(&folder), &[])));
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
