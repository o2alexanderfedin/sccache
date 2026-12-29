// Copyright 2016 Mozilla Foundation
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::cache::utils::get_file_mode;
use crate::cache::{
    Cache, CacheRead, CacheWrite, DecompressionFailure, DirectOutcome, FileObjectSource, Storage,
    write_output,
};
use crate::compiler::args::*;
use crate::compiler::c::{CCompiler, CCompilerKind};
use crate::compiler::cicc::Cicc;
use crate::compiler::clang::Clang;
use crate::compiler::cudafe::CudaFE;
use crate::compiler::diab::Diab;
use crate::compiler::direct_rules;
use crate::compiler::gcc::Gcc;
use crate::compiler::linked::LinkReport;
use crate::compiler::msvc;
use crate::compiler::msvc::Msvc;
use crate::compiler::nvcc::Nvcc;
use crate::compiler::nvcc::NvccHostCompiler;
use crate::compiler::nvhpc::Nvhpc;
use crate::compiler::out_dir::OutDirCheck;
use crate::compiler::preprocessor_cache::{
    DirectInputs, mangle_depfile, root_kept_in_depfile, unmangle_depfile,
};
use crate::compiler::ptxas::Ptxas;
use crate::compiler::rust::{Rust, RustupProxy};
use crate::compiler::tasking_vx::TaskingVX;
#[cfg(feature = "dist-client")]
use crate::dist::pkg;
#[cfg(feature = "dist-client")]
use crate::lru_disk_cache;
use crate::mock_command::{CommandChild, CommandCreatorSync, RunCommand, exit_status};
use crate::server;
use crate::util::{
    Digest, StderrLineObserver, fmt_duration_as_micros, fmt_duration_as_secs,
    resolve_compiler_avoiding_wrapper, run_input_output, run_input_output_observing,
};
use crate::{counted_array, dist};
use async_trait::async_trait;
use filetime::FileTime;
use fs::File;
use fs_err as fs;
use itertools::Itertools as _;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::future::Future;
use std::io::prelude::*;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{self, Stdio};
use std::str;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use tempfile::TempDir;

use crate::errors::*;

/// Can dylibs (shared libraries or proc macros) be distributed on this platform?
#[cfg(all(
    feature = "dist-client",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        target_os = "freebsd"
    )
))]
pub const CAN_DIST_DYLIBS: bool = true;
#[cfg(all(
    feature = "dist-client",
    not(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        target_os = "freebsd"
    ))
))]
pub const CAN_DIST_DYLIBS: bool = false;

#[async_trait]
pub trait CompileCommand<T>: Send + Sync + 'static
where
    T: CommandCreatorSync,
{
    async fn execute(
        &self,
        service: &server::SccacheService<T>,
        creator: &T,
    ) -> Result<process::Output>;

    fn get_executable(&self) -> PathBuf;
    fn get_arguments(&self) -> Vec<OsString>;
    fn get_env_vars(&self) -> Vec<(OsString, OsString)>;
    fn get_cwd(&self) -> PathBuf;
}

#[derive(Debug)]
pub struct CCompileCommand<I>
where
    I: CompileCommandImpl,
{
    cmd: I,
}

impl<I> CCompileCommand<I>
where
    I: CompileCommandImpl,
{
    #[allow(clippy::new_ret_no_self)]
    pub fn new<T>(cmd: I) -> Box<dyn CompileCommand<T>>
    where
        T: CommandCreatorSync,
    {
        Box::new(CCompileCommand { cmd }) as Box<dyn CompileCommand<T>>
    }
}

#[async_trait]
impl<T, I> CompileCommand<T> for CCompileCommand<I>
where
    T: CommandCreatorSync,
    I: CompileCommandImpl,
{
    fn get_executable(&self) -> PathBuf {
        self.cmd.get_executable()
    }
    fn get_arguments(&self) -> Vec<OsString> {
        self.cmd.get_arguments()
    }
    fn get_env_vars(&self) -> Vec<(OsString, OsString)> {
        self.cmd.get_env_vars()
    }
    fn get_cwd(&self) -> PathBuf {
        self.cmd.get_cwd()
    }

    async fn execute(
        &self,
        service: &server::SccacheService<T>,
        creator: &T,
    ) -> Result<process::Output> {
        self.cmd.execute(service, creator).await
    }
}

#[async_trait]
pub trait CompileCommandImpl: Send + Sync + 'static {
    fn get_executable(&self) -> PathBuf;
    fn get_arguments(&self) -> Vec<OsString>;
    fn get_env_vars(&self) -> Vec<(OsString, OsString)>;
    fn get_cwd(&self) -> PathBuf;

    async fn execute<T>(
        &self,
        service: &server::SccacheService<T>,
        creator: &T,
    ) -> Result<process::Output>
    where
        T: CommandCreatorSync;
}

#[derive(Debug)]
pub struct SingleCompileCommand {
    pub executable: PathBuf,
    pub arguments: Vec<OsString>,
    pub env_vars: Vec<(OsString, OsString)>,
    pub cwd: PathBuf,
    /// Whether this compiler participates in the GNU make jobserver.
    ///
    /// Deliberately a field rather than a defaulted builder method: the
    /// compiler then makes every frontend answer, so a new one cannot
    /// silently get this wrong. Getting it wrong in the `true` direction
    /// costs a `fork` per compile; in the `false` direction it costs `rustc`
    /// its parallelism limit, which is what the jobserver exists to enforce.
    pub share_jobserver: bool,
}

#[async_trait]
impl CompileCommandImpl for SingleCompileCommand {
    fn get_executable(&self) -> PathBuf {
        self.executable.clone()
    }
    fn get_arguments(&self) -> Vec<OsString> {
        self.arguments.clone()
    }
    fn get_env_vars(&self) -> Vec<(OsString, OsString)> {
        self.env_vars.clone()
    }
    fn get_cwd(&self) -> PathBuf {
        self.cwd.clone()
    }

    async fn execute<T>(
        &self,
        service: &server::SccacheService<T>,
        creator: &T,
    ) -> Result<process::Output>
    where
        T: CommandCreatorSync,
    {
        let SingleCompileCommand {
            executable,
            arguments,
            env_vars,
            cwd,
            share_jobserver,
        } = self;
        // Resolve compiler avoiding ccache wrappers to prevent double-caching.
        let resolved_executable = resolve_compiler_avoiding_wrapper(executable, env_vars);
        let mut cmd = creator
            .clone()
            .new_command_with_env(&resolved_executable, env_vars.iter().cloned());
        cmd.args(arguments).current_dir(cwd);
        if *share_jobserver {
            cmd.share_jobserver();
        }
        match service.notification_tx() {
            Some(tx) => {
                let tx = tx.clone();
                let observer: StderrLineObserver = Box::new(move |line| {
                    if super::rust::is_rmeta_artifact_notification(line) {
                        let _ = tx.unbounded_send(line.to_vec());
                    }
                });
                run_input_output_observing(cmd, None, Some(observer)).await
            }
            None => run_input_output(cmd, None).await,
        }
    }
}

/// Supported compilers.
#[derive(Debug, PartialEq, Eq, Clone)]
pub enum CompilerKind {
    /// A C compiler.
    C(CCompilerKind),
    /// A Rust compiler.
    Rust,
}

// Used for tests
// Need to be consistent with `Language`
#[allow(dead_code)]
const EXPECTED_LANGUAGE_COUNT: usize = 22;

const DEFAULT_CACHE_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// How long a cache lookup may take before the compilation runs locally
/// instead, from `SCCACHE_CACHE_READ_TIMEOUT_SECS`.
fn cache_read_timeout() -> Duration {
    static TIMEOUT: LazyLock<Duration> = LazyLock::new(|| {
        parse_cache_read_timeout(env::var("SCCACHE_CACHE_READ_TIMEOUT_SECS").ok().as_deref())
    });
    *TIMEOUT
}

fn parse_cache_read_timeout(value: Option<&str>) -> Duration {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return DEFAULT_CACHE_READ_TIMEOUT;
    };
    match value.parse::<u64>() {
        Ok(secs) if secs > 0 => Duration::from_secs(secs),
        _ => {
            warn!(
                "Ignoring invalid SCCACHE_CACHE_READ_TIMEOUT_SECS value {value:?}, using {}s",
                DEFAULT_CACHE_READ_TIMEOUT.as_secs()
            );
            DEFAULT_CACHE_READ_TIMEOUT
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Language {
    AssemblerToPreprocess,
    Assembler,
    C,
    Cxx,
    GenericHeader,
    CHeader,
    CPreprocessed,
    CxxHeader,
    CxxPreprocessed,
    ObjectiveC,
    ObjectiveCHeader,
    ObjectiveCPreprocessed,
    ObjectiveCxx,
    ObjectiveCxxPreprocessed,
    ObjectiveCxxHeader,
    Cuda,
    CudaFE,
    Ptx,
    Cubin,
    Rust,
    Hip,
    CxxModule,
    LlvmIr,
}

impl Language {
    pub fn from_file_name(file: &Path) -> Option<Self> {
        match file.extension().and_then(|e| e.to_str()) {
            // gcc: https://gcc.gnu.org/onlinedocs/gcc/Overall-Options.html
            Some("s") => Some(Language::Assembler),
            Some("S") | Some("sx") => Some(Language::AssemblerToPreprocess),
            Some("c") => Some(Language::C),
            // Could be C or C++
            Some("h") => Some(Language::GenericHeader),
            Some("i") => Some(Language::CPreprocessed),
            Some("C") | Some("cc") | Some("cp") | Some("cpp") | Some("CPP") | Some("cxx")
            | Some("c++") => Some(Language::Cxx),
            Some("ii") => Some(Language::CxxPreprocessed),
            Some("H") | Some("hh") | Some("hp") | Some("hpp") | Some("HPP") | Some("hxx")
            | Some("h++") | Some("tcc") => Some(Language::CxxHeader),
            Some("cppm") | Some("ixx") => Some(Language::CxxModule),
            Some("m") => Some(Language::ObjectiveC),
            Some("mi") => Some(Language::ObjectiveCPreprocessed),
            Some("M") | Some("mm") => Some(Language::ObjectiveCxx),
            Some("mii") => Some(Language::ObjectiveCxxPreprocessed),
            Some("cu") => Some(Language::Cuda),
            Some("ptx") => Some(Language::Ptx),
            Some("cubin") => Some(Language::Cubin),
            // TODO cy
            Some("rs") => Some(Language::Rust),
            Some("hip") => Some(Language::Hip),
            e => {
                trace!("Unknown source extension: {}", e.unwrap_or("(None)"));
                None
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Language::AssemblerToPreprocess => "assemblerToPreprocess",
            Language::Assembler => "assembler",
            Language::C => "c",
            Language::CHeader => "cHeader",
            Language::CPreprocessed => "cPreprocessed",
            Language::Cxx => "c++",
            Language::CxxHeader => "c++Header",
            Language::CxxPreprocessed => "c++Preprocessed",
            Language::GenericHeader => "c/c++",
            Language::ObjectiveC | Language::ObjectiveCHeader => "objc",
            Language::ObjectiveCPreprocessed => "objcPreprocessed",
            Language::ObjectiveCxx | Language::ObjectiveCxxHeader => "objc++",
            Language::ObjectiveCxxPreprocessed => "objc++Preprocessed",
            Language::Cuda => "cuda",
            Language::CudaFE => "cuda",
            Language::Ptx => "ptx",
            Language::Cubin => "cubin",
            Language::Rust => "rust",
            Language::Hip => "hip",
            Language::CxxModule => "c++-module",
            Language::LlvmIr => "llvm-ir",
        }
    }

    pub fn needs_c_preprocessing(self) -> bool {
        !matches!(
            self,
            Language::Assembler
                | Language::CPreprocessed
                | Language::CxxPreprocessed
                | Language::ObjectiveCPreprocessed
                | Language::ObjectiveCxxPreprocessed
                | Language::Rust
                | Language::LlvmIr
        )
    }

    pub fn is_c_like_header(self) -> bool {
        matches!(
            self,
            Language::CHeader
                | Language::CxxHeader
                | Language::ObjectiveCHeader
                | Language::ObjectiveCxxHeader
                | Language::GenericHeader
        )
    }

    pub fn to_c_preprocessed_language(self) -> Option<Language> {
        match self {
            Language::AssemblerToPreprocess => Some(Language::Assembler),
            Language::C => Some(Language::CPreprocessed),
            Language::Cxx => Some(Language::CxxPreprocessed),
            Language::ObjectiveC => Some(Language::ObjectiveCPreprocessed),
            Language::ObjectiveCxx => Some(Language::ObjectiveCxxPreprocessed),
            _ => None,
        }
    }

    /// Common implementation for GCC and Clang language argument mapping
    fn to_compiler_arg(self, cuda_arg: &'static str) -> Option<&'static str> {
        match self {
            Language::AssemblerToPreprocess => Some("assembler-with-cpp"),
            Language::Assembler => Some("assembler"),
            Language::C => Some("c"),
            Language::CHeader => Some("c-header"),
            Language::CPreprocessed => Some("cpp-output"),
            Language::Cxx => Some("c++"),
            Language::CxxHeader => Some("c++-header"),
            Language::CxxPreprocessed => Some("c++-cpp-output"),
            Language::ObjectiveC => Some("objective-c"),
            Language::ObjectiveCHeader => Some("objective-c-header"),
            Language::ObjectiveCPreprocessed => Some("objective-c-cpp-output"),
            Language::ObjectiveCxx => Some("objective-c++"),
            Language::ObjectiveCxxHeader => Some("objective-c++-header"),
            Language::ObjectiveCxxPreprocessed => Some("objective-c++-cpp-output"),
            Language::Cuda => Some(cuda_arg),
            Language::CudaFE => None,
            Language::Ptx => None,
            Language::Cubin => None,
            Language::Rust => None, // Let the compiler decide
            Language::Hip => Some("hip"),
            Language::GenericHeader => None, // Let the compiler decide
            Language::CxxModule => Some("c++-module"),
            Language::LlvmIr => Some("ir"),
        }
    }

    /// Returns the GCC-specific language argument for the `-x` flag
    /// https://gcc.gnu.org/onlinedocs/gcc/Overall-Options.html
    pub fn to_gcc_arg(self) -> Option<&'static str> {
        self.to_compiler_arg("cu")
    }

    /// Returns the Clang-specific language argument for the `-x` flag
    /// https://github.com/llvm/llvm-project/blob/main/clang/include/clang/Driver/Types.def
    pub fn to_clang_arg(self) -> Option<&'static str> {
        self.to_compiler_arg("cuda")
    }
}

impl CompilerKind {
    pub fn lang_kind(&self, lang: &Language) -> String {
        match lang {
            Language::AssemblerToPreprocess | Language::Assembler => "Assembler",
            Language::C
            | Language::CHeader
            | Language::CPreprocessed
            | Language::Cxx
            | Language::CxxHeader
            | Language::CxxModule
            | Language::CxxPreprocessed
            | Language::GenericHeader
            | Language::ObjectiveC
            | Language::ObjectiveCHeader
            | Language::ObjectiveCPreprocessed
            | Language::ObjectiveCxx
            | Language::ObjectiveCxxHeader
            | Language::ObjectiveCxxPreprocessed => "C/C++",
            Language::Cuda => "CUDA",
            Language::CudaFE => "CUDA (Device code)",
            Language::Ptx => "PTX",
            Language::Cubin => "CUBIN",
            Language::Rust => "Rust",
            Language::Hip => "HIP",
            Language::LlvmIr => "LLVM IR",
        }
        .to_string()
    }
    pub fn lang_comp_kind(&self, lang: &Language) -> String {
        let textual_lang = lang.as_str().to_owned();
        match self {
            CompilerKind::C(CCompilerKind::Clang) => textual_lang + " [clang]",
            CompilerKind::C(CCompilerKind::Diab) => textual_lang + " [diab]",
            CompilerKind::C(CCompilerKind::Gcc) => textual_lang + " [gcc]",
            CompilerKind::C(CCompilerKind::Msvc) => textual_lang + " [msvc]",
            CompilerKind::C(CCompilerKind::Nvcc) => textual_lang + " [nvcc]",
            CompilerKind::C(CCompilerKind::CudaFE) => textual_lang + " [cudafe++]",
            CompilerKind::C(CCompilerKind::Cicc) => textual_lang + " [cicc]",
            CompilerKind::C(CCompilerKind::Ptxas) => textual_lang + " [ptxas]",
            CompilerKind::C(CCompilerKind::Nvhpc) => textual_lang + " [nvhpc]",
            CompilerKind::C(CCompilerKind::TaskingVX) => textual_lang + " [taskingvx]",
            CompilerKind::Rust => textual_lang,
        }
    }
}

#[cfg(feature = "dist-client")]
pub type DistPackagers = (
    Box<dyn pkg::InputsPackager>,
    Box<dyn pkg::ToolchainPackager>,
    Box<dyn OutputsRewriter>,
);

enum CacheLookupResult {
    Success(CompileResult, process::Output),
    Miss(MissType),
}

/// An interface to a compiler for argument parsing.
pub trait Compiler<T>: Send + Sync + 'static
where
    T: CommandCreatorSync,
{
    /// Return the kind of compiler.
    fn kind(&self) -> CompilerKind;
    /// Retrieve a packager
    #[cfg(feature = "dist-client")]
    fn get_toolchain_packager(&self) -> Box<dyn pkg::ToolchainPackager>;
    /// Determine whether `arguments` are supported by this compiler.
    fn parse_arguments(
        &self,
        arguments: &[OsString],
        cwd: &Path,
        env_vars: &[(OsString, OsString)],
    ) -> CompilerArguments<Box<dyn CompilerHasher<T> + 'static>>;
    fn box_clone(&self) -> Box<dyn Compiler<T>>;
}

impl<T: CommandCreatorSync> Clone for Box<dyn Compiler<T>> {
    fn clone(&self) -> Box<dyn Compiler<T>> {
        self.box_clone()
    }
}

pub trait CompilerProxy<T>: Send + Sync + 'static
where
    T: CommandCreatorSync + Sized,
{
    /// Maps the executable to be used in `cwd` to the true, proxied compiler.
    ///
    /// Returns the absolute path to the true compiler and the timestamp of
    /// timestamp of the true compiler. Iff the resolution fails,
    /// the returned future resolves to an error with more information.
    fn resolve_proxied_executable(
        &self,
        creator: T,
        cwd: PathBuf,
        env_vars: &[(OsString, OsString)],
    ) -> Pin<Box<dyn Future<Output = Result<(PathBuf, FileTime)>> + Send + 'static>>;

    /// Create a clone of `Self` and puts it in a `Box`
    fn box_clone(&self) -> Box<dyn CompilerProxy<T>>;
}

impl<T: CommandCreatorSync> Clone for Box<dyn CompilerProxy<T>> {
    fn clone(&self) -> Box<dyn CompilerProxy<T>> {
        self.box_clone()
    }
}

/// An interface to a compiler for hash key generation, the result of
/// argument parsing.
#[async_trait]
pub trait CompilerHasher<T>: fmt::Debug + Send + 'static
where
    T: CommandCreatorSync,
{
    /// Given information about a compiler command, generate a hash key
    /// that can be used for cache lookups, as well as any additional
    /// information that can be reused for compilation if necessary.
    #[allow(clippy::too_many_arguments)]
    async fn generate_hash_key(
        &mut self,
        creator: &T,
        cwd: PathBuf,
        env_vars: Vec<(OsString, OsString)>,
        may_dist: bool,
        pool: &tokio::runtime::Handle,
        rewrite_includes_only: bool,
        storage: Arc<dyn Storage>,
        cache_control: CacheControl,
    ) -> Result<HashResult<T>>;

    /// Return the state of any `--color` option passed to the compiler.
    fn color_mode(&self) -> ColorMode;

    /// Look up a cached compile result in `storage`. If not found, run the
    /// compile and store the result.
    #[allow(clippy::too_many_arguments)]
    async fn get_cached_or_compile(
        &mut self,
        service: &server::SccacheService<T>,
        dist_client: Option<Arc<dyn dist::Client>>,
        creator: T,
        storage: Arc<dyn Storage>,
        arguments: Vec<OsString>,
        cwd: PathBuf,
        env_vars: Vec<(OsString, OsString)>,
        cache_control: CacheControl,
        pool: tokio::runtime::Handle,
    ) -> Result<(CompileResult, process::Output)> {
        let out_pretty = self.output_pretty().into_owned();
        debug!("[{}]: get_cached_or_compile: {:?}", out_pretty, arguments);
        let start = Instant::now();
        let may_dist = dist_client.is_some();
        let rewrite_includes_only = match dist_client {
            Some(ref client) => client.rewrite_includes_only(),
            _ => false,
        };
        let result = self
            .generate_hash_key(
                &creator,
                cwd.clone(),
                env_vars.clone(),
                may_dist,
                &pool,
                rewrite_includes_only,
                storage.clone(),
                cache_control,
            )
            .await;
        debug!(
            "[{}]: generate_hash_key took {}",
            out_pretty,
            fmt_duration_as_secs(&start.elapsed())
        );
        let (key, compilation, weak_toolchain_key, direct_cache_type) = match result {
            Err(e) => {
                return match e.downcast::<ProcessError>() {
                    Ok(ProcessError(output)) => {
                        debug!("[{}]: process error: {:?}", out_pretty, output);
                        Ok((CompileResult::Error, output))
                    }
                    Err(e) => Err(e),
                };
            }
            Ok(HashResult {
                key,
                compilation,
                weak_toolchain_key,
                direct_cache_type,
            }) => (key, compilation, weak_toolchain_key, direct_cache_type),
        };
        debug!("[{}]: Hash key: {}", out_pretty, key);
        // If `ForceRecache` is enabled, we won't check the cache.
        let start = Instant::now();
        let link_report = compilation.link_report();
        let out_dir_check = compilation.out_dir_check();
        let mut link_objects = Vec::new();
        // An entry that keeps the `OUT_DIR` of another folder sends this folder to its own key.
        let mut key = key;
        let cache_status = async {
            if cache_control == CacheControl::ForceNoCache {
                anyhow::Ok(Cache::None)
            } else if cache_control == CacheControl::ForceRecache {
                // Store where a lookup from this folder reads: an entry that keeps the
                // `OUT_DIR` of another folder is not overwritten.
                if let Some(check) = &out_dir_check
                    && let Ok(Cache::Hit(mut entry)) = storage.get(&key).await
                    && check.elsewhere(&mut entry)
                {
                    key = check.own_key(&key);
                }
                Ok(Cache::Recache)
            } else {
                let mut status = storage.get(&key).await?;
                if let (Cache::Hit(entry), Some(check)) = (&mut status, &out_dir_check)
                    && check.elsewhere(entry)
                {
                    key = check.own_key(&key);
                    status = storage.get(&key).await?;
                }
                match (status, link_report.clone()) {
                    (Cache::Hit(entry), Some(link)) => match link.check(entry, &pool).await? {
                        Some((entry, objects)) => {
                            link_objects = objects;
                            Ok(Cache::Hit(entry))
                        }
                        None => Ok(Cache::Miss),
                    },
                    (status, _) => Ok(status),
                }
            }
        };

        // Set a maximum time limit for the cache to respond before we forge
        // ahead ourselves with a compilation.
        let timeout = cache_read_timeout();
        let cache_status = async {
            let res = tokio::time::timeout(timeout, cache_status).await;
            let duration = start.elapsed();
            (res, duration)
        };

        // Check the result of the cache lookup.
        let outputs = compilation
            .outputs()
            .map(|output| FileObjectSource {
                path: cwd.join(output.path),
                ..output
            })
            .collect::<Vec<_>>();
        let depfile_root = compilation.depfile_root().map(Path::to_path_buf);
        let depfile_target = compilation.depfile_target();

        let cache_status = cache_status.await;
        let lookup = match cache_status {
            (Ok(Ok(Cache::Hit(mut entry))), duration) => {
                debug!(
                    "[{}]: Cache hit in {}",
                    out_pretty,
                    fmt_duration_as_secs(&duration)
                );
                let output = process::Output {
                    status: exit_status(0),
                    stdout: compilation.cached_stdout(entry.get_stdout()),
                    stderr: entry.get_stderr(),
                };

                let mut filtered_outputs: Vec<_> = if compilation.is_locally_preprocessed() {
                    // In this mode, cache entries are exclusively distinguished by their preprocessed
                    // source contents. But two files may differ in their names and / or the names of
                    // included files while still producing the same preprocessed output, so they get the
                    // same cache entry. That entry will have wrong (file names) dependency informaton in
                    // the dependency file except for the compilation unit that originally produced it.
                    // Since we did local preprocessing, that should already have produced the dependency
                    // file - just leave that one alone and don't overwrite it from the cache.
                    outputs
                        .iter()
                        .filter(|fobj_source| fobj_source.key != DEPFILE_KEY)
                        .cloned()
                        .collect()
                } else {
                    // In this mode, no local preprocessing was done, so the dependency file (if any)
                    // has not been created. But in this mode, the cache key also includes a lot of
                    // information about filenames (and less relevant here, file hashes), so it *is* safe
                    // to restore the dependency file from the cache. Basedirs leave the tree root out of
                    // the key, so the dependency file is stored without it and gets this tree's root back.
                    outputs.clone()
                };
                filtered_outputs.extend(link_objects);

                let hit = CompileResult::CacheHit(duration, direct_cache_type);
                let extract_start = Instant::now();
                let extracted = extract_outputs(
                    entry,
                    filtered_outputs,
                    depfile_root.clone(),
                    depfile_target,
                    &pool,
                )
                .await;
                debug!(
                    "[{}]: Extracted outputs in {}",
                    out_pretty,
                    fmt_duration_as_micros(&extract_start.elapsed())
                );
                match extracted {
                    Ok(true) => Ok(CacheLookupResult::Success(hit, output)),
                    Ok(false) => {
                        debug!(
                            "[{}]: Cached dependency file needs a basedir this compilation cannot put back",
                            out_pretty
                        );
                        Ok(CacheLookupResult::Miss(MissType::Normal))
                    }
                    Err(e) => {
                        if e.downcast_ref::<DecompressionFailure>().is_some() {
                            debug!("[{}]: Failed to decompress object", out_pretty);
                            Ok(CacheLookupResult::Miss(MissType::CacheReadError))
                        } else if direct_cache_type == DirectCacheType::Hit {
                            // A direct hit never fails the build: compile instead.
                            debug!(
                                "[{}]: A direct hit could not write its outputs: {:#}",
                                out_pretty, e
                            );
                            Ok(CacheLookupResult::Miss(MissType::CacheReadError))
                        } else {
                            Err(e)
                        }
                    }
                }
            }
            (Ok(Ok(Cache::Miss)), duration) => {
                debug!(
                    "[{}]: Cache miss in {}",
                    out_pretty,
                    fmt_duration_as_secs(&duration)
                );
                Ok(CacheLookupResult::Miss(MissType::Normal))
            }
            (Ok(Ok(Cache::None)), duration) => {
                debug!(
                    "[{}]: Cache none in {}",
                    out_pretty,
                    fmt_duration_as_secs(&duration)
                );
                Ok(CacheLookupResult::Miss(MissType::ForcedNoCache))
            }
            (Ok(Ok(Cache::Recache)), duration) => {
                debug!(
                    "[{}]: Cache recache in {}",
                    out_pretty,
                    fmt_duration_as_secs(&duration)
                );
                Ok(CacheLookupResult::Miss(MissType::ForcedRecache))
            }
            (Ok(Err(err)), duration) => {
                error!(
                    "[{}]: Cache read error: {:?} in {}",
                    out_pretty,
                    err,
                    fmt_duration_as_secs(&duration)
                );
                Ok(CacheLookupResult::Miss(MissType::CacheReadError))
            }
            (Err(_), duration) => {
                debug!(
                    "[{}]: Cache timed out {}",
                    out_pretty,
                    fmt_duration_as_secs(&duration)
                );
                Ok(CacheLookupResult::Miss(MissType::TimedOut))
            }
        }?;

        match lookup {
            CacheLookupResult::Success(compile_result, output) => {
                Ok::<_, Error>((compile_result, output))
            }
            CacheLookupResult::Miss(miss_type) => {
                // Cache miss, so compile it.
                let start = Instant::now();

                #[cfg(feature = "dist-client")]
                if may_dist
                    && !compilation.is_locally_preprocessed()
                    && cache_control == CacheControl::Default
                {
                    // This compilation only had enough information to find and use a cache entry (or to
                    // run a local compile, which doesn't need locally preprocessed code).
                    // For distributed compilation, the local preprocessing step still needs to be done.
                    return self
                        .get_cached_or_compile(
                            service,
                            dist_client,
                            creator,
                            storage,
                            arguments,
                            cwd,
                            env_vars,
                            CacheControl::ForceRecache,
                            pool,
                        )
                        .await;
                }

                let direct_inputs = compilation.direct_inputs();
                let (cacheable, dist_type, compiler_result) = dist_or_local_compile(
                    service,
                    dist_client,
                    creator,
                    cwd,
                    compilation,
                    weak_toolchain_key,
                    out_pretty.clone(),
                )
                .await?;
                let duration_compilation = start.elapsed();
                if !compiler_result.status.success() {
                    debug!(
                        "[{}]: Compiled in {}, but failed, not storing in cache",
                        out_pretty,
                        fmt_duration_as_secs(&duration_compilation)
                    );
                    return Ok((
                        CompileResult::CompileFailed(dist_type, duration_compilation),
                        compiler_result,
                    ));
                }
                if miss_type == MissType::ForcedNoCache {
                    // Do not cache
                    debug!(
                        "[{}]: Compiled in {}, but not caching",
                        out_pretty,
                        fmt_duration_as_secs(&duration_compilation)
                    );
                    return Ok((
                        CompileResult::NotCached(dist_type, duration_compilation),
                        compiler_result,
                    ));
                }
                if cacheable != Cacheable::Yes {
                    // Not cacheable
                    debug!(
                        "[{}]: Compiled in {}, but not cacheable",
                        out_pretty,
                        fmt_duration_as_secs(&duration_compilation)
                    );
                    return Ok((
                        CompileResult::NotCacheable(dist_type, duration_compilation),
                        compiler_result,
                    ));
                }
                // An input that changed during the compile: the object may be of the new text,
                // and the key is of the old one. As ccache does, neither the result nor the
                // direct entry is stored (CR-01).
                if let Some(inputs) = &direct_inputs
                    && let Some(path) = inputs.changed(storage.file_digests())
                {
                    debug!(
                        "[{}]: {} changed during the compile, so the result is not stored",
                        out_pretty,
                        path.display()
                    );
                    if let Some(direct_key) = &inputs.direct_key {
                        storage.withdraw_preprocessor_cache_entry(direct_key, &key);
                        storage.record_direct(DirectOutcome::EntryRefused(direct_rules::TOO_NEW));
                    }
                    return Ok((
                        CompileResult::NotCacheable(dist_type, duration_compilation),
                        compiler_result,
                    ));
                }
                debug!(
                    "[{}]: Compiled in {}, storing in cache",
                    out_pretty,
                    fmt_duration_as_secs(&duration_compilation)
                );
                let start_create_artifact = Instant::now();
                // The compile succeeded, so a fault here is only a failed cache write.
                let scanned = out_dir_check.as_ref().map(|_| outputs.clone());
                let entry = async {
                    let mut entry = outputs_to_cache_entry(
                        outputs,
                        storage.plain_entries(),
                        depfile_root,
                        &pool,
                    )
                    .await
                    .context("failed to zip up compiler outputs")?;
                    entry.put_stdout(&compiler_result.stdout)?;
                    entry.put_stderr(&compiler_result.stderr)?;
                    if let Some(link) = link_report {
                        entry = link.put(entry, &pool).await?;
                    }
                    if let (Some(check), Some(scanned)) = (out_dir_check, scanned) {
                        entry = check.put(entry, &scanned, &pool).await?;
                    }
                    anyhow::Ok(entry)
                }
                .await;
                debug!(
                    "[{}]: Created cache artifact in {}",
                    out_pretty,
                    fmt_duration_as_secs(&start_create_artifact.elapsed())
                );

                let out_pretty2 = out_pretty.clone();
                // Try to finish storing the newly-written cache
                // entry. We'll get the result back elsewhere.
                let future = async move {
                    let start = Instant::now();
                    match storage.put(&key, entry?).await {
                        Ok(_) => {
                            debug!("[{}]: Stored in cache successfully!", out_pretty2);
                            Ok(CacheWriteInfo {
                                object_file_pretty: out_pretty2,
                                duration: start.elapsed(),
                            })
                        }
                        Err(e) => Err(e),
                    }
                };
                let future = Box::pin(future);
                Ok((
                    CompileResult::CacheMiss(
                        miss_type,
                        dist_type,
                        duration_compilation,
                        direct_cache_type,
                        future,
                    ),
                    compiler_result,
                ))
            }
        }
        .with_context(|| format!("failed to store `{}` to cache", out_pretty))
    }

    /// A descriptive string about the file that we're going to be producing.
    ///
    /// This is primarily intended for debug logging and such, not for actual
    /// artifact generation.
    fn output_pretty(&self) -> Cow<'_, str>;

    fn box_clone(&self) -> Box<dyn CompilerHasher<T>>;

    fn language(&self) -> Language;
}

#[cfg(not(feature = "dist-client"))]
async fn dist_or_local_compile<T>(
    service: &server::SccacheService<T>,
    _dist_client: Option<Arc<dyn dist::Client>>,
    creator: T,
    _cwd: PathBuf,
    compilation: Box<dyn Compilation<T>>,
    _weak_toolchain_key: String,
    out_pretty: String,
) -> Result<(Cacheable, DistType, process::Output)>
where
    T: CommandCreatorSync,
{
    let mut path_transformer = dist::PathTransformer::new();
    let (compile_cmd, _dist_compile_cmd, cacheable) = compilation
        .generate_compile_commands(&mut path_transformer, true)
        .context("Failed to generate compile commands")?;

    debug!("[{}]: Compiling locally", out_pretty);
    compile_cmd
        .execute(&service, &creator)
        .await
        .map(move |o| (cacheable, DistType::NoDist, o))
}

#[cfg(feature = "dist-client")]
async fn dist_or_local_compile<T>(
    service: &server::SccacheService<T>,
    dist_client: Option<Arc<dyn dist::Client>>,
    creator: T,
    cwd: PathBuf,
    compilation: Box<dyn Compilation<T>>,
    weak_toolchain_key: String,
    out_pretty: String,
) -> Result<(Cacheable, DistType, process::Output)>
where
    T: CommandCreatorSync,
{
    use std::io;

    let rewrite_includes_only = match dist_client {
        Some(ref client) => client.rewrite_includes_only(),
        _ => false,
    };
    let mut path_transformer = dist::PathTransformer::new();
    let (compile_cmd, dist_compile_cmd, cacheable) = compilation
        .generate_compile_commands(&mut path_transformer, rewrite_includes_only)
        .context("Failed to generate compile commands")?;

    let dist_client = match dist_compile_cmd.clone().and(dist_client) {
        Some(dc) => dc,
        None => {
            debug!("[{}]: Compiling locally", out_pretty);
            return compile_cmd
                .execute(service, &creator)
                .await
                .map(move |o| (cacheable, DistType::NoDist, o));
        }
    };

    debug!("[{}]: Attempting distributed compilation", out_pretty);
    let out_pretty2 = out_pretty.clone();

    let local_executable = compile_cmd.get_executable();
    let local_executable2 = compile_cmd.get_executable();

    let do_dist_compile = async move {
        let mut dist_compile_cmd =
            dist_compile_cmd.context("Could not create distributed compile command")?;
        debug!("[{}]: Creating distributed compile request", out_pretty);
        let dist_output_paths = compilation
            .outputs()
            .map(|output| path_transformer.as_dist_abs(&cwd.join(output.path)))
            .collect::<Option<_>>()
            .context("Failed to adapt an output path for distributed compile")?;
        let (inputs_packager, toolchain_packager, outputs_rewriter) =
            compilation.into_dist_packagers(path_transformer)?;

        debug!(
            "[{}]: Identifying dist toolchain for {:?}",
            out_pretty, local_executable
        );
        let (dist_toolchain, maybe_dist_compile_executable) = dist_client
            .put_toolchain(local_executable, weak_toolchain_key, toolchain_packager)
            .await?;
        let mut tc_archive = None;
        if let Some((dist_compile_executable, archive_path)) = maybe_dist_compile_executable {
            dist_compile_cmd.executable = dist_compile_executable;
            tc_archive = Some(archive_path);
        }

        debug!("[{}]: Requesting allocation", out_pretty);
        let jares = dist_client.do_alloc_job(dist_toolchain.clone()).await?;
        let job_alloc = match jares {
            dist::AllocJobResult::Success {
                job_alloc,
                need_toolchain: true,
            } => {
                debug!(
                    "[{}]: Sending toolchain {} for job {}",
                    out_pretty, dist_toolchain.archive_id, job_alloc.job_id
                );

                match dist_client
                    .do_submit_toolchain(job_alloc.clone(), dist_toolchain)
                    .await
                    .map_err(|e| e.context("Could not submit toolchain"))?
                {
                    dist::SubmitToolchainResult::Success => Ok(job_alloc),
                    dist::SubmitToolchainResult::JobNotFound => {
                        bail!("Job {} not found on server", job_alloc.job_id)
                    }
                    dist::SubmitToolchainResult::CannotCache => bail!(
                        "Toolchain for job {} could not be cached by server",
                        job_alloc.job_id
                    ),
                }
            }
            dist::AllocJobResult::Success {
                job_alloc,
                need_toolchain: false,
            } => Ok(job_alloc),
            dist::AllocJobResult::Fail { msg } => {
                Err(anyhow!("Failed to allocate job").context(msg))
            }
        }?;
        let job_id = job_alloc.job_id;
        let server_id = job_alloc.server_id;
        debug!("[{}]: Running job", out_pretty);
        let ((job_id, server_id), (jres, path_transformer)) = dist_client
            .do_run_job(
                job_alloc,
                dist_compile_cmd,
                dist_output_paths,
                inputs_packager,
            )
            .await
            .map(move |res| ((job_id, server_id), res))
            .with_context(|| {
                format!(
                    "could not run distributed compilation job on {:?}",
                    server_id
                )
            })?;

        let mut jc = match jres {
            dist::RunJobResult::Complete(jc) => jc,
            dist::RunJobResult::JobNotFound => bail!("Job {} not found on server", job_id),
        };
        debug!(
            "fetched {:?}",
            jc.outputs
                .iter()
                .map(|(p, bs)| (p, bs.lens().to_string()))
                .collect::<Vec<_>>()
        );
        let mut output_paths: Vec<PathBuf> = vec![];
        macro_rules! try_or_cleanup {
            ($v:expr) => {{
                match $v {
                    Ok(v) => v,
                    Err(e) => {
                        // Do our best to clear up. We may end up deleting a file that we just wrote over
                        // the top of, but it's better to clear up too much than too little
                        for local_path in output_paths.iter() {
                            if let Err(e) = fs::remove_file(local_path) {
                                if e.kind() != io::ErrorKind::NotFound {
                                    warn!("{} while attempting to clear up {}", e, local_path.display())
                                }
                            }
                        }
                        return Err(e)
                    },
                }
            }};
        }

        for (path, output_data) in jc.outputs {
            let len = output_data.lens().actual;
            let local_path = try_or_cleanup!(
                path_transformer
                    .to_local(&path)
                    .with_context(|| format!("unable to transform output path {}", path))
            );
            output_paths.push(local_path);
            // Do this first so cleanup works correctly
            let local_path = output_paths.last().expect("nothing in vec after push");

            let mut file =
                try_or_cleanup!(File::create(local_path).with_context(|| format!(
                    "Failed to create output file {}",
                    local_path.display()
                )));
            let count = try_or_cleanup!(
                io::copy(&mut output_data.into_reader(), &mut file)
                    .with_context(|| format!("Failed to write output to {}", local_path.display()))
            );

            assert!(count == len);
        }
        let extra_inputs = match tc_archive {
            Some(p) => vec![p],
            None => vec![],
        };
        try_or_cleanup!(
            outputs_rewriter
                .handle_outputs(&path_transformer, &output_paths, &extra_inputs)
                .with_context(|| "failed to rewrite outputs from compile")
        );

        if jc.output.code != 0 {
            // Add server info to help diagnose host-specific failures, e.g. due to flaky hardware.
            // Failed builds are not cached so this tampering should not cause too much trouble.
            let server_info = format!("sccache: Job failed on server {}:\n", server_id.addr());
            jc.output
                .stderr
                .splice(0..0, server_info.as_bytes().to_vec());
        }

        Ok((DistType::Ok(server_id), jc.output.into()))
    };

    use futures::TryFutureExt;
    do_dist_compile
        .or_else(move |e| async move {
            if let Some(HttpClientError(_)) = e.downcast_ref::<HttpClientError>() {
                Err(e)
            } else if let Some(lru_disk_cache::Error::FileTooLarge) =
                e.downcast_ref::<lru_disk_cache::Error>()
            {
                Err(anyhow!(
                    "Could not cache dist toolchain for {:?} locally.
                 Increase `toolchain_cache_size` or decrease the toolchain archive size.",
                    local_executable2
                ))
            } else {
                // `{:#}` prints the error and the causes in a single line.
                let errmsg = format!("{:#}", e);
                warn!(
                    "[{}]: Could not perform distributed compile, falling back to local: {}",
                    out_pretty2, errmsg
                );

                compile_cmd
                    .execute(service, &creator)
                    .await
                    .map(|o| (DistType::Error, o))
            }
        })
        .map_ok(move |(dt, o)| (cacheable, dt, o))
        .await
}

impl<T: CommandCreatorSync> Clone for Box<dyn CompilerHasher<T>> {
    fn clone(&self) -> Box<dyn CompilerHasher<T>> {
        self.box_clone()
    }
}

/// An interface to a compiler for actually invoking compilation.
pub trait Compilation<T>: Send
where
    T: CommandCreatorSync,
{
    /// Given information about a compiler command, generate a command that can
    /// execute the compiler.
    fn generate_compile_commands(
        &self,
        path_transformer: &mut dist::PathTransformer,
        rewrite_includes_only: bool,
    ) -> Result<(
        Box<dyn CompileCommand<T>>,
        Option<dist::CompileCommand>,
        Cacheable,
    )>;

    /// Create a function that will create the inputs used to perform a distributed compilation
    #[cfg(feature = "dist-client")]
    fn into_dist_packagers(
        self: Box<Self>,
        _path_transformer: dist::PathTransformer,
    ) -> Result<DistPackagers>;

    fn is_locally_preprocessed(&self) -> bool {
        true
    }

    /// The inputs of a compile with a direct key, to check after the compile (see
    /// [`DirectInputs`]). `None`: no check.
    fn direct_inputs(&self) -> Option<DirectInputs> {
        None
    }

    /// The basedir the dependency file is relative to: stored in the cache
    /// without it and restored with it, so another checkout can use it.
    fn depfile_root(&self) -> Option<&Path> {
        None
    }

    /// The target that the dependency file of this compilation names, as the
    /// compiler writes it. A dependency file from the cache gets it in place of
    /// the target of the compilation that stored it (see [`with_depfile_target`]).
    fn depfile_target(&self) -> Option<Vec<u8>> {
        None
    }

    /// Adjust the stdout replayed from a cache hit for this compilation.
    fn cached_stdout(&self, stdout: Vec<u8>) -> Vec<u8> {
        stdout
    }

    /// Returns an iterator over the results of this compilation.
    ///
    /// Each item is a descriptive (and unique) name of the output paired with
    /// the path where it'll show up.
    fn outputs<'a>(&'a self) -> Box<dyn Iterator<Item = FileObjectSource> + 'a>;

    /// Set if this compilation links a program, whose inputs only the linker knows.
    fn link_report(&self) -> Option<LinkReport> {
        None
    }

    /// Set if the key holds the `OUT_DIR` without its folder.
    fn out_dir_check(&self) -> Option<OutDirCheck> {
        None
    }
}

#[cfg(feature = "dist-client")]
pub trait OutputsRewriter: Send {
    /// Perform any post-compilation handling of outputs, given a Vec of the dist_path and local_path
    fn handle_outputs(
        self: Box<Self>,
        path_transformer: &dist::PathTransformer,
        output_paths: &[PathBuf],
        extra_inputs: &[PathBuf],
    ) -> Result<()>;
}

#[cfg(feature = "dist-client")]
pub struct NoopOutputsRewriter;
#[cfg(feature = "dist-client")]
impl OutputsRewriter for NoopOutputsRewriter {
    fn handle_outputs(
        self: Box<Self>,
        _path_transformer: &dist::PathTransformer,
        _output_paths: &[PathBuf],
        _extra_inputs: &[PathBuf],
    ) -> Result<()> {
        Ok(())
    }
}

/// The key of the dependency file among a compilation's outputs.
const DEPFILE_KEY: &str = "d";

/// The key of the tree root that a stored dependency file keeps, see
/// [`root_kept_in_depfile`]. Only a compilation in that root may restore it.
const DEPFILE_ROOT_KEY: &str = "d_root";

/// Create a cache entry from `outputs`, with `depfile_root` left out of the
/// dependency file, see [`mangle_depfile`]. `plain`: the objects are not
/// compressed (see [`CacheWrite::from_objects`]).
async fn outputs_to_cache_entry(
    mut outputs: Vec<FileObjectSource>,
    plain: bool,
    depfile_root: Option<PathBuf>,
    pool: &tokio::runtime::Handle,
) -> Result<CacheWrite> {
    let depfile = match outputs.iter().position(|o| o.key == DEPFILE_KEY) {
        Some(i) if depfile_root.is_some() => Some(outputs.remove(i)),
        _ => None,
    };
    let mut entry = CacheWrite::from_objects(outputs, plain, pool).await?;
    if let (Some(depfile), Some(root)) = (depfile, depfile_root) {
        entry = pool
            .spawn_blocking(move || -> Result<CacheWrite> {
                let mut f = match fs::File::open(&depfile.path) {
                    Ok(f) => f,
                    Err(_) if depfile.optional => return Ok(entry),
                    Err(e) => return Err(e.into()),
                };
                let mode = get_file_mode(&f)?;
                let mut contents = vec![];
                f.read_to_end(&mut contents)?;
                let contents = mangle_depfile(&contents, &root)?;
                entry.put_object(&depfile.key, &mut &*contents, mode)?;
                if let Some(kept) = root_kept_in_depfile(&root)? {
                    entry.put_object(DEPFILE_ROOT_KEY, &mut &*kept, None)?;
                }
                Ok(entry)
            })
            .await??;
    }
    Ok(entry)
}

/// Put `target` in place of the first target of a dependency file: the text
/// before its first `": "`, as ccache does. A dependency file from the cache
/// names the target of the compilation that stored it, and make would not see
/// an edit of a header for a rule of another target. No change when the file
/// has no `": "` or names `target` already.
fn with_depfile_target<'a>(depfile: &'a [u8], target: &[u8]) -> Cow<'a, [u8]> {
    match memchr::memmem::find(depfile, b": ") {
        Some(colon) if depfile[..colon] != *target => {
            Cow::Owned([target, &depfile[colon..]].concat())
        }
        _ => Cow::Borrowed(depfile),
    }
}

/// Extract `outputs` from a cache entry, with `depfile_root` put back into the
/// dependency file, see [`unmangle_depfile`], and `depfile_target` as its
/// target, see [`with_depfile_target`]. `false`, with nothing extracted, if
/// `depfile_root` cannot be put back.
async fn extract_outputs(
    mut entry: CacheRead,
    mut outputs: Vec<FileObjectSource>,
    depfile_root: Option<PathBuf>,
    depfile_target: Option<Vec<u8>>,
    pool: &tokio::runtime::Handle,
) -> Result<bool> {
    // Write nothing unless every output is there: the dependency file is
    // written first, and a miss must not leave it behind.
    if let Some(key) = entry.missing_object(&outputs) {
        debug!("The cache entry has no object {key}");
        bail!(DecompressionFailure);
    }
    if let Some(i) = outputs.iter().position(|o| o.key == DEPFILE_KEY) {
        let depfile = outputs.remove(i);
        let restored = pool
            .spawn_blocking(move || -> Result<Option<CacheRead>> {
                let mut contents = vec![];
                let mode = match entry.get_object(&depfile.key, &mut contents) {
                    Ok(mode) => mode,
                    Err(_) if depfile.optional => return Ok(Some(entry)),
                    Err(e) => return Err(e),
                };
                let mut kept = vec![];
                if entry.get_object(DEPFILE_ROOT_KEY, &mut kept).is_ok() {
                    let this = match depfile_root.as_deref() {
                        Some(root) => root_kept_in_depfile(root)?,
                        None => None,
                    };
                    if this.as_deref() != Some(&kept[..]) {
                        return Ok(None);
                    }
                }
                let Some(contents) = unmangle_depfile(&contents, depfile_root.as_deref())? else {
                    return Ok(None);
                };
                let contents = match &depfile_target {
                    Some(target) => with_depfile_target(&contents, target).into_owned(),
                    None => contents.into_owned(),
                };
                write_output(&depfile.path, false, |to| {
                    to.write_all(&contents)?;
                    Ok(mode)
                })?;
                Ok(Some(entry))
            })
            .await??;
        match restored {
            Some(restored) => entry = restored,
            None => return Ok(false),
        }
    }
    entry.extract_objects(outputs, pool).await?;
    Ok(true)
}

/// Result of generating a hash from a compiler command.
pub struct HashResult<T>
where
    T: CommandCreatorSync,
{
    /// The hash key of the inputs.
    pub key: String,
    /// An object to use for the actual compilation, if necessary.
    pub compilation: Box<dyn Compilation<T> + 'static>,
    /// A weak key that may be used to identify the toolchain
    pub weak_toolchain_key: String,
    /// The type of direct cache that was performed for a compiler command.
    pub direct_cache_type: DirectCacheType,
}

/// Possible results of parsing compiler arguments.
#[derive(Debug, PartialEq, Eq)]
pub enum CompilerArguments<T> {
    /// Commandline can be handled.
    Ok(T),
    /// Cannot cache this compilation.
    CannotCache(&'static str, Option<String>),
    /// This commandline is not a compile.
    NotCompilation,
}

macro_rules! cannot_cache {
    ($why:expr) => {
        return CompilerArguments::CannotCache($why, None)
    };
    ($why:expr, $extra_info:expr) => {
        return CompilerArguments::CannotCache($why, Some($extra_info))
    };
}

macro_rules! try_or_cannot_cache {
    ($arg:expr, $why:expr) => {{
        match $arg {
            Ok(arg) => arg,
            Err(e) => cannot_cache!($why, e.to_string()),
        }
    }};
}

/// Specifics about distributed compilation.
#[derive(Debug, PartialEq, Eq)]
pub enum DistType {
    /// Distribution was not enabled.
    NoDist,
    /// Distributed compile success.
    Ok(dist::ServerId),
    /// Distributed compile failed.
    Error,
}

/// Specifics about the direct cache hit types for direct mode.
#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub enum DirectCacheType {
    Hit,
    Miss,
    NotAttempted,
    /// Verify mode found an entry and ran the preprocessor; the compile used the key of its
    /// output. `outcome` is `VerifyOk`, `VerifyMismatch` (the entry's result key was another
    /// one, so the entry was removed) or `VerifyFailed` (an input changed during the compile).
    /// It is neither a direct hit nor a direct miss.
    Verified {
        outcome: DirectOutcome,
    },
}

/// Specifics about cache misses.
#[derive(Debug, PartialEq, Eq)]
pub enum MissType {
    /// The compilation was not found in the cache, nothing more.
    Normal,
    /// Do not cache the results of the compilation.
    ForcedNoCache,
    /// Cache lookup was overridden, recompilation was forced.
    ForcedRecache,
    /// Cache took too long to respond.
    TimedOut,
    /// Error reading from cache
    CacheReadError,
}

/// Information about a successful cache write.
pub struct CacheWriteInfo {
    pub object_file_pretty: String,
    pub duration: Duration,
}

/// The result of a compilation or cache retrieval.
pub enum CompileResult {
    /// An error made the compilation not possible.
    Error,
    /// Result was found in cache.
    CacheHit(Duration, DirectCacheType),
    /// Result was not found in cache.
    ///
    /// The `CacheWriteFuture` will resolve when the result is finished
    /// being stored in the cache.
    CacheMiss(
        MissType,
        DistType,
        Duration, // Compilation time
        DirectCacheType,
        Pin<Box<dyn Future<Output = Result<CacheWriteInfo>> + Send>>,
    ),
    /// Not in cache and do not cache the results of the compilation.
    NotCached(DistType, Duration),
    /// Not in cache, but the compilation result was determined to be not cacheable.
    NotCacheable(DistType, Duration),
    /// Not in cache, but compilation failed.
    CompileFailed(DistType, Duration),
}

/// The state of `--color` options passed to a compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ColorMode {
    Off,
    On,
    #[default]
    Auto,
}

/// Can't derive(Debug) because of `CacheWriteFuture`.
impl fmt::Debug for CompileResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            CompileResult::Error => write!(f, "CompileResult::Error"),
            CompileResult::CacheHit(ref d, ref ht) => {
                write!(f, "CompileResult::CacheHit({:?}, {:?})", d, ht)
            }
            CompileResult::CacheMiss(ref m, ref dt, ref d, ref ht, _) => {
                write!(
                    f,
                    "CompileResult::CacheMiss({:?}, {:?}, {:?}, {:?}, _)",
                    d, m, dt, ht
                )
            }
            CompileResult::NotCached(ref dt, ref d) => {
                write!(f, "CompileResult::NotCached({:?}, {:?}_", dt, d)
            }
            CompileResult::NotCacheable(ref dt, ref d) => {
                write!(f, "CompileResult::NotCacheable({:?}, {:?}_", dt, d)
            }
            CompileResult::CompileFailed(ref dt, ref d) => {
                write!(f, "CompileResult::CompileFailed({:?}, {:?})", dt, d)
            }
        }
    }
}

/// Can't use derive(PartialEq) because of the `CacheWriteFuture`.
impl PartialEq<CompileResult> for CompileResult {
    fn eq(&self, other: &CompileResult) -> bool {
        match (self, other) {
            (&CompileResult::Error, &CompileResult::Error) => true,
            (CompileResult::CacheHit(_, ht), CompileResult::CacheHit(_, ht2)) => ht == ht2,
            (
                CompileResult::CacheMiss(m, dt, _, ht, _),
                CompileResult::CacheMiss(n, dt2, _, ht2, _),
            ) => m == n && dt == dt2 && ht == ht2,
            (CompileResult::NotCached(dt, _), CompileResult::NotCached(dt2, _)) => dt == dt2,
            (CompileResult::NotCacheable(dt, _), CompileResult::NotCacheable(dt2, _)) => dt == dt2,
            (CompileResult::CompileFailed(dt, _), CompileResult::CompileFailed(dt2, _)) => {
                dt == dt2
            }
            _ => false,
        }
    }
}

/// Can this result be stored in cache?
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Cacheable {
    Yes,
    No,
}

/// Control of caching behavior.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CacheControl {
    /// Default caching behavior.
    Default,
    /// Do not cache the results of the compilation.
    ForceNoCache,
    /// Ignore existing cache entries, force recompilation.
    ForceRecache,
}

/// Creates a future that will write `contents` to `path` inside of a temporary
/// directory.
///
/// The future will resolve to the temporary directory and an absolute path
/// inside that temporary directory with a file that has the same filename as
/// `path` contains the `contents` specified.
///
/// Note that when the `TempDir` is dropped it will delete all of its contents
/// including the path returned.
pub async fn write_temp_file(
    pool: &tokio::runtime::Handle,
    path: &Path,
    contents: Vec<u8>,
) -> Result<(TempDir, PathBuf)> {
    let path = path.to_owned();
    pool.spawn_blocking(move || {
        let dir = tempfile::Builder::new().prefix("sccache").tempdir()?;
        let src = dir.path().join(path);
        let mut file = File::create(&src)?;
        file.write_all(&contents)?;
        Ok::<_, anyhow::Error>((dir, src))
    })
    .await?
    .context("failed to write temporary file")
}

/// Returns true if the given path looks like a program known to have
/// a rustc compatible interface.
fn is_rustc_like<P: AsRef<Path>>(p: P) -> bool {
    matches!(
        p.as_ref()
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .as_deref(),
        Some("rustc") | Some("clippy-driver")
    )
}

/// Returns true if the given path looks like cudafe++
fn is_nvidia_cudafe<P: AsRef<Path>>(p: P) -> bool {
    matches!(
        p.as_ref()
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .as_deref(),
        Some("cudafe++")
    )
}

/// Returns true if the given path looks like cicc
fn is_nvidia_cicc<P: AsRef<Path>>(p: P) -> bool {
    matches!(
        p.as_ref()
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .as_deref(),
        Some("cicc")
    )
}

/// Returns true if the given path looks like ptxas
fn is_nvidia_ptxas<P: AsRef<Path>>(p: P) -> bool {
    matches!(
        p.as_ref()
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .as_deref(),
        Some("ptxas")
    )
}

/// Returns true if the given path looks like a c compiler program
///
/// This does not check c compilers, it only report programs that are definitely not rustc
fn is_known_c_compiler<P: AsRef<Path>>(p: P) -> bool {
    matches!(
        p.as_ref()
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .as_deref(),
        Some(
            "cc" | "c++"
                | "gcc"
                | "g++"
                | "clang"
                | "clang++"
                | "clang-cl"
                | "cl"
                | "nvc"
                | "nvc++"
                | "nvcc"
        )
    )
}

/// If `executable` is a known compiler, return `Some(Box<Compiler>)`.
async fn detect_compiler<T>(
    creator: T,
    executable: &Path,
    cwd: &Path,
    args: &[OsString],
    env: &[(OsString, OsString)],
    pool: &tokio::runtime::Handle,
    dist_archive: Option<PathBuf>,
) -> Result<(Box<dyn Compiler<T>>, Option<Box<dyn CompilerProxy<T>>>)>
where
    T: CommandCreatorSync,
{
    trace!("detect_compiler: {}", executable.display());
    // First, see if this looks like rustc.

    let maybe_rustc_executable = if is_rustc_like(executable) {
        Some(executable.to_path_buf())
    } else if env.iter().any(|(k, _)| k == OsStr::new("CARGO")) {
        // If not, detect the scenario where cargo is configured to wrap rustc with something other than sccache.
        // This happens when sccache is used as a `RUSTC_WRAPPER` and another tool is used as a
        // `RUSTC_WORKSPACE_WRAPPER`. In that case rustc will be the first argument rather than the command.
        //
        // The check for the `CARGO` env acts as a guardrail against false positives.
        // https://doc.rust-lang.org/cargo/reference/environment-variables.html#environment-variables-cargo-reads
        args.iter()
            .next()
            .filter(|arg1| is_rustc_like(arg1))
            .map(PathBuf::from)
    } else {
        None
    };

    let pool = pool.clone();

    let rustc_executable = if let Some(ref rustc_executable) = maybe_rustc_executable {
        rustc_executable
    } else if is_nvidia_cudafe(executable) {
        debug!("Found cudafe++");
        return CCompiler::new(
            CudaFE {
                // TODO: Use nvcc --version
                version: Some(String::new()),
            },
            executable.to_owned(),
            &pool,
        )
        .await
        .map(|c| (Box::new(c) as Box<dyn Compiler<T>>, None));
    } else if is_nvidia_cicc(executable) {
        debug!("Found cicc");
        return CCompiler::new(
            Cicc {
                // TODO: Use nvcc --version
                version: Some(String::new()),
            },
            executable.to_owned(),
            &pool,
        )
        .await
        .map(|c| (Box::new(c) as Box<dyn Compiler<T>>, None));
    } else if is_nvidia_ptxas(executable) {
        debug!("Found ptxas");
        return CCompiler::new(
            Ptxas {
                // TODO: Use nvcc --version
                version: Some(String::new()),
            },
            executable.to_owned(),
            &pool,
        )
        .await
        .map(|c| (Box::new(c) as Box<dyn Compiler<T>>, None));
    } else if is_known_c_compiler(executable) {
        let cc = detect_c_compiler(creator, executable, args, cwd, env.to_vec(), pool).await;
        return cc.map(|c| (c, None));
    } else {
        // Even if it does not look like rustc like it might still be rustc driver
        // so we do full check
        executable
    };

    match resolve_rust_compiler(
        creator.clone(),
        executable,
        rustc_executable.to_path_buf(),
        env,
        cwd.to_path_buf(),
        dist_archive,
        pool.clone(),
    )
    .await
    {
        Ok(res) => Ok(res),
        Err(e) => {
            // in case we attempted to test for rustc while it didn't look like it, fallback to c compiler detection one lat time
            if maybe_rustc_executable.is_none() {
                let executable = executable.to_path_buf();
                let cc =
                    detect_c_compiler(creator, executable, args, cwd, env.to_vec(), pool).await;
                cc.map(|c| (c, None))
            } else {
                Err(e)
            }
        }
    }
}

/// Tries to verify that provided executable is really rust compiler
/// or rust driver
async fn resolve_rust_compiler<T>(
    creator: T,
    executable: &Path,
    rustc_executable: PathBuf,
    env: &[(OsString, OsString)],
    cwd: PathBuf,
    dist_archive: Option<PathBuf>,
    pool: tokio::runtime::Handle,
) -> Result<(Box<dyn Compiler<T>>, Option<Box<dyn CompilerProxy<T>>>)>
where
    T: CommandCreatorSync,
{
    let mut child = creator
        .clone()
        .new_command_with_env(executable, env.iter().cloned());
    // We're wrapping rustc if the executable doesn't match the detected rustc_executable. In this case the wrapper
    // expects rustc as the first argument.
    if rustc_executable != executable {
        child.arg(&rustc_executable);
    }

    child.args(&["-vV"]);

    let rustc_vv = run_input_output(child, None).await.map(|output| {
        if let Ok(stdout) = String::from_utf8(output.stdout.clone())
            && stdout.starts_with("rustc ")
        {
            return Ok(stdout);
        }
        Err(ProcessError(output))
    })?;

    // rustc -vV verification status
    match rustc_vv {
        Ok(rustc_verbose_version) => {
            let rustc_executable2 = rustc_executable.clone();

            let proxy = RustupProxy::find_proxy_executable::<T>(
                &rustc_executable2,
                "rustup",
                creator.clone(),
                env,
            );
            use futures::TryFutureExt;
            let creator1 = creator.clone();
            let res = proxy.and_then(move |proxy| async move {
                match proxy {
                    Ok(Some(proxy)) => {
                        trace!("Found rustup proxy executable");
                        // take the pathbuf for rustc as resolved by the proxy
                        match proxy.resolve_proxied_executable(creator1, cwd, env).await {
                            Ok((resolved_path, _time)) => {
                                trace!("Resolved path with rustup proxy {:?}", resolved_path);
                                Ok((Some(proxy), resolved_path))
                            }
                            Err(e) => {
                                trace!("Could not resolve compiler with rustup proxy: {}", e);
                                Ok((None, rustc_executable))
                            }
                        }
                    }
                    Ok(None) => {
                        trace!("Did not find rustup");
                        Ok((None, rustc_executable))
                    }
                    Err(e) => {
                        trace!("Did not find rustup due to {}, compiling without proxy", e);
                        Ok((None, rustc_executable))
                    }
                }
            });

            let (proxy, resolved_rustc) = res
                .await
                .map(|(proxy, resolved_compiler_executable)| {
                    (
                        proxy
                            .map(Box::new)
                            .map(|x: Box<RustupProxy>| x as Box<dyn CompilerProxy<T>>),
                        resolved_compiler_executable,
                    )
                })
                .unwrap_or_else(|_e| {
                    trace!("Compiling rust without proxy");
                    (None, rustc_executable2)
                });

            debug!("Using rustc at path: {resolved_rustc:?}");

            Rust::new(
                creator,
                resolved_rustc,
                env,
                &rustc_verbose_version,
                dist_archive,
                pool,
            )
            .await
            .map(|c| {
                (
                    Box::new(c) as Box<dyn Compiler<T>>,
                    proxy as Option<Box<dyn CompilerProxy<T>>>,
                )
            })
        }
        Err(e) => Err(e).context("Failed to launch subprocess for compiler determination"),
    }
}

ArgData! {
    PassThrough(OsString),
}
use self::ArgData::PassThrough as Detect_PassThrough;

// Establish a set of compiler flags that are required for
// valid execution of the compiler even in preprocessor mode.
// If the requested compiler invocatiomn has any of these arguments
// propagate them when doing our compiler vendor detection
//
// Current known required flags:
// ccbin/compiler-bindir needed for nvcc
//  This flag specifies the host compiler to use otherwise
//  gcc is expected to exist on the PATH. So if gcc doesn't exist
//  compiler detection fails if we don't pass along the ccbin arg
counted_array!(static ARGS: [ArgInfo<ArgData>; _] = [
    take_arg!("--compiler-bindir", OsString, CanBeSeparated(b'='), Detect_PassThrough),
    take_arg!("-ccbin", OsString, CanBeSeparated(b'='), Detect_PassThrough),
]);

/// Ask `executable` for the version of the assembler it would run.
///
/// Going through the compiler rather than looking for `as` ourselves means the
/// answer accounts for the search paths the compiler was built with.
async fn assembler_version<T>(
    creator: &T,
    executable: &Path,
    extra_args: &[&str],
    env: &[(OsString, OsString)],
) -> Option<String>
where
    T: CommandCreatorSync,
{
    let mut cmd = creator.clone().new_command_sync(executable);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .envs(env.iter().map(|s| (&s.0, &s.1)))
        .args(extra_args)
        .arg("-Wa,--version")
        // Empty input from stdin and the object to stdout, so that asking for a
        // version leaves nothing behind. The assembler prints its version and
        // exits without assembling, so the object never materializes.
        .arg("-x")
        .arg("assembler")
        .arg("-c")
        .arg("-")
        .arg("-o")
        .arg("-");
    trace!("assembler_version: {:?}", cmd);
    let output = cmd.spawn().await.ok()?.wait_with_output().await.ok()?;

    if !output.status.success() {
        debug!(
            "Failed to get the assembler version: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    // The rest of what `--version` prints is copyright boilerplate.
    let version = str::from_utf8(&output.stdout)
        .ok()?
        .lines()
        .next()?
        .trim()
        .to_owned();
    if version.is_empty() {
        return None;
    }
    Some(version)
}

/// Ask `executable` where the assembler it would run lives.
async fn assembler_path<T>(
    creator: &T,
    executable: &Path,
    extra_args: &[&str],
    cwd: &Path,
    env: &[(OsString, OsString)],
) -> Option<PathBuf>
where
    T: CommandCreatorSync,
{
    let mut cmd = creator.clone().new_command_sync(executable);
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .envs(env.iter().map(|s| (&s.0, &s.1)))
        .args(extra_args)
        .arg("-print-prog-name=as");
    trace!("assembler_path: {:?}", cmd);
    let output = cmd.spawn().await.ok()?.wait_with_output().await.ok()?;

    if !output.status.success() {
        return None;
    }
    let name = str::from_utf8(&output.stdout).ok()?.trim();
    if name.is_empty() {
        return None;
    }
    // GCC answers with a bare name when it leaves finding the assembler to
    // $PATH, and clang does the same when there is nothing to find, so finish
    // the search the way the compiler will: against the client's $PATH.
    let paths = env
        .iter()
        .find(|(k, _)| k == "PATH")
        .map(|(_, v)| v.clone())
        .or_else(|| env::var_os("PATH"));
    which::which_in(name, paths, cwd).ok()
}

/// Identify the assembler `executable` hands the compilation off to.
///
/// GCC never assembles by itself, and clang doesn't either when its integrated
/// assembler is disabled, so without this the object file depends on a program
/// that nothing in the cache key accounts for. The assembler gets identified the
/// same way the compiler is, by both its contents and the version it reports:
/// the contents catch a rebuild that didn't bump the version, the version speaks
/// for wrappers like Apple's `as`, where the binary we find isn't what ends up
/// doing the work.
async fn detect_assembler<T>(
    creator: &T,
    executable: &Path,
    extra_args: &[&str],
    cwd: &Path,
    env: &[(OsString, OsString)],
    pool: &tokio::runtime::Handle,
) -> Option<String>
where
    T: CommandCreatorSync,
{
    let version = assembler_version(creator, executable, extra_args, env).await;
    let path = assembler_path(creator, executable, extra_args, cwd, env).await;
    let contents = match &path {
        Some(path) => Digest::file(path, pool)
            .await
            .map_err(|e| debug!("Failed to hash assembler {}: {}", path.display(), e))
            .ok(),
        None => None,
    };
    if version.is_none() && contents.is_none() {
        return None;
    }
    debug!("Found assembler {:?} at {:?}", version, path);

    let mut m = Digest::new();
    m.update(version.unwrap_or_default().as_bytes());
    m.update(contents.unwrap_or_default().as_bytes());
    Some(m.finish())
}

async fn detect_c_compiler<T, P>(
    creator: T,
    executable: P,
    arguments: &[OsString],
    cwd: &Path,
    env: Vec<(OsString, OsString)>,
    pool: tokio::runtime::Handle,
) -> Result<Box<dyn Compiler<T>>>
where
    T: CommandCreatorSync,
    P: AsRef<Path>,
{
    trace!("detect_c_compiler");

    // NVCC needs to be first as msvc, clang, or gcc could
    // be the underlying host compiler for nvcc
    // Both clang and clang-cl define _MSC_VER on Windows, so we first
    // check for MSVC, then check whether _MT is defined, which is the
    // difference between clang and clang-cl.
    // NVHPC needs a custom version line since `__VERSION__` evaluates
    // to the EDG version.
    //
    // We prefix the information we need with `compiler_id` and `compiler_version`
    // so that we can support compilers that insert pre-amble code even in `-E` mode
    let test = b"
#if defined(__NVCC__) && defined(__NVCOMPILER)
compiler_id=nvcc-nvhpc
compiler_version=__CUDACC_VER_MAJOR__.__CUDACC_VER_MINOR__.__CUDACC_VER_BUILD__
#elif defined(__NVCC__) && defined(_MSC_VER)
compiler_id=nvcc-msvc
compiler_version=__CUDACC_VER_MAJOR__.__CUDACC_VER_MINOR__.__CUDACC_VER_BUILD__
#elif defined(__NVCC__)
compiler_id=nvcc
compiler_version=__CUDACC_VER_MAJOR__.__CUDACC_VER_MINOR__.__CUDACC_VER_BUILD__
#elif defined(_MSC_VER) && !defined(__clang__)
compiler_id=msvc
#elif defined(_MSC_VER) && defined(_MT)
compiler_id=msvc-clang
#elif defined(__NVCOMPILER)
compiler_id=nvhpc
compiler_version=__NVCOMPILER_MAJOR__.__NVCOMPILER_MINOR__.__NVCOMPILER_PATCHLEVEL__
#elif defined(__clang__) && defined(__cplusplus) && defined(__apple_build_version__)
compiler_id=apple-clang++
#elif defined(__clang__) && defined(__cplusplus)
compiler_id=clang++
#elif defined(__clang__) && defined(__apple_build_version__)
compiler_id=apple-clang
#elif defined(__clang__)
compiler_id=clang
#elif defined(__GNUC__) && defined(__cplusplus)
compiler_id=g++
#elif defined(__GNUC__)
compiler_id=gcc
#elif defined(__DCC__)
compiler_id=diab
#elif defined(__CTC__)
compiler_id=tasking_vx
#else
compiler_id=unknown
#endif
compiler_version=__VERSION__
"
    .to_vec();
    let (tempdir, src) = write_temp_file(&pool, "testfile.c".as_ref(), test).await?;

    // Resolve compiler avoiding ccache wrappers to prevent double-caching.
    let executable = executable.as_ref();
    let resolved_executable = resolve_compiler_avoiding_wrapper(executable, &env);

    let mut cmd = creator.clone().new_command_sync(&resolved_executable);
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .envs(env.iter().map(|s| (&s.0, &s.1)));

    // Iterate over all the arguments for compilation and extract
    // any that are required for any valid execution of the compiler.
    // Allowing our compiler vendor detection to always properly execute
    for arg in ArgsIter::new(arguments.iter().cloned(), &ARGS[..]) {
        let arg = arg.unwrap_or_else(|_| Argument::Raw(OsString::from("")));
        if let Some(Detect_PassThrough(_)) = arg.get_data() {
            let required_arg = arg.normalize(NormalizedDisposition::Concatenated);
            cmd.args(&required_arg.iter_os_strings().collect_vec());
        }
    }

    cmd.arg("-E").arg(src);
    trace!("compiler {:?}", cmd);
    let child = cmd.spawn().await?;
    let output = child
        .wait_with_output()
        .await
        .context("failed to read child output")?;

    drop(tempdir);

    let stdout = match str::from_utf8(&output.stdout) {
        Ok(s) => s,
        Err(_) => bail!("Failed to parse output"),
    };
    let mut lines = stdout.lines().filter_map(|line| {
        let line = line.trim();
        if line.starts_with("compiler_id=") {
            Some(line.strip_prefix("compiler_id=").unwrap())
        } else if line.starts_with("compiler_version=") {
            Some(line.strip_prefix("compiler_version=").unwrap())
        } else {
            None
        }
    });
    if let Some(kind) = lines.next() {
        let executable = resolved_executable;
        let version = lines
            .next()
            // In case the compiler didn't expand the macro.
            .filter(|&line| line != "__VERSION__")
            .map(str::to_owned);
        match kind {
            "clang" | "clang++" | "apple-clang" | "apple-clang++" => {
                debug!("Found {}", kind);
                let assembler_digest = detect_assembler(
                    &creator,
                    &executable,
                    &["-fno-integrated-as"],
                    cwd,
                    &env,
                    &pool,
                )
                .await;
                return CCompiler::new(
                    Clang {
                        clangplusplus: kind.ends_with("++"),
                        is_appleclang: kind.starts_with("apple-"),
                        version: version.clone(),
                        assembler_digest,
                    },
                    executable,
                    &pool,
                )
                .await
                .map(|c| Box::new(c) as Box<dyn Compiler<T>>);
            }
            "diab" => {
                debug!("Found diab");
                return CCompiler::new(
                    Diab {
                        version: version.clone(),
                    },
                    executable,
                    &pool,
                )
                .await
                .map(|c| Box::new(c) as Box<dyn Compiler<T>>);
            }
            "gcc" | "g++" => {
                debug!("Found {}", kind);
                let assembler_digest =
                    detect_assembler(&creator, &executable, &[], cwd, &env, &pool).await;
                return CCompiler::new(
                    Gcc {
                        gplusplus: kind == "g++",
                        version: version.clone(),
                        assembler_digest,
                    },
                    executable,
                    &pool,
                )
                .await
                .map(|c| Box::new(c) as Box<dyn Compiler<T>>);
            }
            "msvc" | "msvc-clang" => {
                let is_clang = kind == "msvc-clang";
                debug!("Found MSVC (is clang: {})", is_clang);
                let prefix = msvc::detect_showincludes_prefix(
                    &creator,
                    executable.as_ref(),
                    is_clang,
                    env,
                    &pool,
                )
                .await?;
                trace!("showIncludes prefix: '{}'", prefix);

                return CCompiler::new(
                    Msvc {
                        includes_prefix: prefix,
                        is_clang,
                        version: version.clone(),
                    },
                    executable,
                    &pool,
                )
                .await
                .map(|c| Box::new(c) as Box<dyn Compiler<T>>);
            }
            "nvcc" | "nvcc-msvc" | "nvcc-nvhpc" => {
                let host_compiler = match kind {
                    "nvcc-nvhpc" => NvccHostCompiler::Nvhpc,
                    "nvcc-msvc" => NvccHostCompiler::Msvc,
                    "nvcc" => NvccHostCompiler::Gcc,
                    &_ => NvccHostCompiler::Gcc,
                };
                let host_compiler_version = lines
                    .next()
                    // In case the compiler didn't expand the macro.
                    .filter(|&line| line != "__VERSION__")
                    .map(str::to_owned);

                return CCompiler::new(
                    Nvcc {
                        host_compiler,
                        version,
                        host_compiler_version,
                    },
                    executable,
                    &pool,
                )
                .await
                .map(|c| Box::new(c) as Box<dyn Compiler<T>>);
            }
            "nvhpc" => {
                debug!("Found NVHPC");
                return CCompiler::new(
                    Nvhpc {
                        nvcplusplus: kind == "nvc++",
                        version: version.clone(),
                    },
                    executable,
                    &pool,
                )
                .await
                .map(|c| Box::new(c) as Box<dyn Compiler<T>>);
            }
            "tasking_vx" => {
                debug!("Found Tasking VX");
                return CCompiler::new(TaskingVX, executable, &pool)
                    .await
                    .map(|c| Box::new(c) as Box<dyn Compiler<T>>);
            }
            _ => (),
        }
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    debug!("nothing useful in detection output {:?}", stdout);
    debug!("compiler status: {}", output.status);
    debug!("compiler stderr:\n{}", stderr);

    bail!(stderr.into_owned())
}

/// If `executable` is a known compiler, return a `Box<Compiler>` containing information about it.
pub async fn get_compiler_info<T>(
    creator: T,
    executable: &Path,
    cwd: &Path,
    args: &[OsString],
    env: &[(OsString, OsString)],
    pool: &tokio::runtime::Handle,
    dist_archive: Option<PathBuf>,
) -> Result<(Box<dyn Compiler<T>>, Option<Box<dyn CompilerProxy<T>>>)>
where
    T: CommandCreatorSync,
{
    let pool = pool.clone();
    detect_compiler(creator, executable, cwd, args, env, &pool, dist_archive).await
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::cache::disk::DiskCache;
    use crate::cache::{CacheMode, CacheRead, DirectOutcome};
    use crate::compiler::PreprocessorCacheEntry;
    use crate::compiler::{FileClock, FileDigests};
    use crate::config::PreprocessorCacheModeConfig;
    use crate::mock_command::*;
    use crate::test::mock_storage::{DirectWrite, MockStorage};
    use crate::test::utils::*;
    use fs::File;
    use std::io::{Cursor, Write};
    use std::sync::Arc;
    use std::time::Duration;
    use test_case::test_case;
    use tokio::runtime::Runtime;

    #[test]
    fn test_parse_cache_read_timeout() {
        assert_eq!(parse_cache_read_timeout(Some("5")), Duration::from_secs(5));
        assert_eq!(
            parse_cache_read_timeout(Some(" 2 ")),
            Duration::from_secs(2)
        );
        assert_eq!(parse_cache_read_timeout(None), DEFAULT_CACHE_READ_TIMEOUT);
        for invalid in ["", "0", "-1", "1.5", "abc"] {
            assert_eq!(
                parse_cache_read_timeout(Some(invalid)),
                DEFAULT_CACHE_READ_TIMEOUT,
                "{invalid:?}"
            );
        }
    }

    fn depfile_output(path: PathBuf, optional: bool) -> FileObjectSource {
        FileObjectSource {
            key: DEPFILE_KEY.to_string(),
            path,
            optional,
        }
    }

    fn to_cache_read(entry: CacheWrite) -> CacheRead {
        CacheRead::from(Cursor::new(entry.finish().unwrap())).unwrap()
    }

    /// A dependency file stored from one tree is restored naming another.
    #[test]
    fn test_depfile_through_cache_entry() {
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle();
        let dir = tempfile::tempdir().unwrap();
        let (tree_a, tree_b) = (dir.path().join("a"), dir.path().join("b"));
        let depfile = |tree: &Path| format!("main.o: {}\n", tree.join("main.c").display());
        let (stored, restored) = (dir.path().join("stored.d"), dir.path().join("restored.d"));
        fs::write(&stored, depfile(&tree_a)).unwrap();

        let entry = runtime
            .block_on(outputs_to_cache_entry(
                vec![depfile_output(stored, false)],
                false,
                Some(tree_a),
                pool,
            ))
            .unwrap();
        let outputs = vec![depfile_output(restored.clone(), false)];
        let extracted = runtime
            .block_on(extract_outputs(
                to_cache_read(entry),
                outputs,
                Some(tree_b.clone()),
                None,
                pool,
            ))
            .unwrap();
        assert!(extracted);
        assert_eq!(fs::read_to_string(&restored).unwrap(), depfile(&tree_b));
    }

    /// A compilation outside every basedir cannot restore a dependency file
    /// stored from a tree, and nothing is extracted.
    #[test]
    fn test_depfile_without_root_is_not_extracted() {
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle();
        let dir = tempfile::tempdir().unwrap();
        let tree = dir.path().join("tree");
        let stored = dir.path().join("stored.d");
        fs::write(
            &stored,
            format!("main.o: {}\n", tree.join("main.c").display()),
        )
        .unwrap();
        let object = dir.path().join("main.o");
        fs::write(&object, "object").unwrap();

        let entry = runtime
            .block_on(outputs_to_cache_entry(
                vec![
                    FileObjectSource {
                        key: "obj".to_string(),
                        path: object.clone(),
                        optional: false,
                    },
                    depfile_output(stored, false),
                ],
                false,
                Some(tree),
                pool,
            ))
            .unwrap();
        fs::remove_file(&object).unwrap();
        let restored = dir.path().join("restored.d");
        let outputs = vec![
            FileObjectSource {
                key: "obj".to_string(),
                path: object.clone(),
                optional: false,
            },
            depfile_output(restored.clone(), false),
        ];
        let extracted = runtime
            .block_on(extract_outputs(
                to_cache_read(entry),
                outputs,
                None,
                None,
                pool,
            ))
            .unwrap();
        assert!(!extracted);
        assert!(!restored.exists());
        assert!(!object.exists());
    }

    /// A missing dependency file is skipped if optional, and an error if not,
    /// both when storing and when restoring.
    #[test]
    fn test_depfile_missing() {
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle();
        let dir = tempfile::tempdir().unwrap();
        let tree = Some(dir.path().join("tree"));
        let missing = dir.path().join("missing.d");

        let store = |optional| {
            runtime.block_on(outputs_to_cache_entry(
                vec![depfile_output(missing.clone(), optional)],
                false,
                tree.clone(),
                pool,
            ))
        };
        assert!(store(false).is_err());
        let entry = store(true).unwrap();

        let restored = dir.path().join("restored.d");
        let entry = to_cache_read(entry);
        let extracted = runtime
            .block_on(extract_outputs(
                entry,
                vec![depfile_output(restored.clone(), true)],
                tree.clone(),
                None,
                pool,
            ))
            .unwrap();
        assert!(extracted);
        assert!(!restored.exists());

        let entry = to_cache_read(CacheWrite::new());
        assert!(
            runtime
                .block_on(extract_outputs(
                    entry,
                    vec![depfile_output(restored.clone(), false)],
                    tree,
                    None,
                    pool,
                ))
                .is_err()
        );
        assert!(!restored.exists());
    }

    /// The first target of a dependency file becomes the given target; the rest
    /// stays as it is.
    #[test]
    fn the_target_of_a_depfile_is_rewritten() {
        let depfile = b"a.o: src/x.c \\\n  inc/t.h\ninc/t.h:\n";
        assert_eq!(
            &*with_depfile_target(depfile, b"b.o"),
            b"b.o: src/x.c \\\n  inc/t.h\ninc/t.h:\n"
        );
        assert!(matches!(
            with_depfile_target(depfile, b"a.o"),
            Cow::Borrowed(d) if d == depfile
        ));
        let no_rule = b"just text\n";
        assert!(matches!(
            with_depfile_target(no_rule, b"b.o"),
            Cow::Borrowed(d) if d == no_rule
        ));
    }

    /// A dependency file from the cache names the target of the restoring
    /// compilation.
    #[test]
    fn a_restored_depfile_names_this_target() {
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle();
        let dir = tempfile::tempdir().unwrap();
        let (stored, restored) = (dir.path().join("stored.d"), dir.path().join("restored.d"));
        fs::write(&stored, "first.o: x.c\n").unwrap();
        let entry = runtime
            .block_on(outputs_to_cache_entry(
                vec![depfile_output(stored, false)],
                false,
                None,
                pool,
            ))
            .unwrap();
        let extracted = runtime
            .block_on(extract_outputs(
                to_cache_read(entry),
                vec![depfile_output(restored.clone(), false)],
                None,
                Some(b"q$$x.o".to_vec()),
                pool,
            ))
            .unwrap();
        assert!(extracted);
        assert_eq!(fs::read_to_string(&restored).unwrap(), "q$$x.o: x.c\n");
    }

    /// An entry that lacks an object a compilation needs writes no output, not
    /// even the dependency file that is extracted first: a miss must not leave
    /// a stale output behind.
    #[test]
    fn a_missing_object_writes_no_output() {
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle();
        let dir = tempfile::tempdir().unwrap();
        let (stored, restored) = (dir.path().join("stored.d"), dir.path().join("restored.d"));
        fs::write(&stored, "foo.o: foo.c\n").unwrap();
        let entry = runtime
            .block_on(outputs_to_cache_entry(
                vec![depfile_output(stored, false)],
                false,
                None,
                pool,
            ))
            .unwrap();
        let object = dir.path().join("foo.o");
        let outputs = vec![
            depfile_output(restored.clone(), false),
            FileObjectSource {
                key: "obj".to_string(),
                path: object.clone(),
                optional: false,
            },
        ];
        let extracted = runtime.block_on(extract_outputs(
            to_cache_read(entry),
            outputs,
            None,
            None,
            pool,
        ));
        assert!(extracted.is_err());
        assert!(!restored.exists(), "the .d of an entry with no object");
        assert!(!object.exists());
    }

    /// A compiler writes a tree root with a space escaped for make (`a\ b`), so
    /// the stored dependency file keeps that root. Only a compilation in the
    /// same root may restore it; in another root it is a miss, never a
    /// dependency file that names the first tree.
    #[test]
    fn a_depfile_of_a_root_that_needs_escaping_stays_in_its_tree() {
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle();
        let dir = tempfile::tempdir().unwrap();
        let (tree_a, tree_b) = (dir.path().join("a b"), dir.path().join("b"));
        let escaped = tree_a.display().to_string().replace(' ', "\\ ");
        let depfile = format!("foo.o: {escaped}/foo.c {escaped}/inc/foo.h\n");
        let stored = dir.path().join("stored.d");
        fs::write(&stored, &depfile).unwrap();
        let entry = || {
            let outputs = vec![depfile_output(stored.clone(), false)];
            let root = Some(tree_a.clone());
            let entry = runtime.block_on(outputs_to_cache_entry(outputs, false, root, pool));
            to_cache_read(entry.unwrap())
        };
        let restore = |root: &Path, restored: &Path| {
            let outputs = vec![depfile_output(restored.to_path_buf(), false)];
            let root = Some(root.to_path_buf());
            runtime
                .block_on(extract_outputs(entry(), outputs, root, None, pool))
                .unwrap()
        };

        let other = dir.path().join("other.d");
        assert!(!restore(&tree_b, &other), "another tree must miss");
        assert!(!other.exists());

        let same = dir.path().join("same.d");
        assert!(restore(&tree_a, &same));
        assert_eq!(fs::read_to_string(&same).unwrap(), depfile);
    }

    /// Compile `foo.c`, which includes `h.h`, with `-c foo.c -o foo.o` and
    /// preprocessor cache mode on. The direct-mode lookup finds an entry that
    /// names the result `ddd…d` (a key of 64 hex digits), and the lookup of that result gives
    /// `result`. `before` runs before the compile, in its folder. The compile
    /// writes `compiled` to `foo.o`, and needs no preprocessor run. The runtime
    /// is returned, because the store future of a miss runs on it.
    fn compile_after_a_direct_hit(
        result: Result<Cache>,
        before: impl FnOnce(&Path),
    ) -> (
        Result<(CompileResult, process::Output)>,
        PathBuf,
        TestFixture,
        Runtime,
    ) {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let storage = Arc::new(MockStorage::new(None, true));
        let service = server::SccacheService::mock_with_storage(storage.clone(), pool.clone());
        let cwd = f.tempdir.path().to_path_buf();
        std::fs::write(cwd.join("foo.c"), "#include \"h.h\"\n").unwrap();
        let header = cwd.join("h.h");
        std::fs::write(&header, "int h;\n").unwrap();
        let digest = Digest::reader_sync(File::open(&header).unwrap()).unwrap();
        let mut entry = crate::compiler::preprocessor_cache::PreprocessorCacheEntry::new();
        entry.add_result(&"d".repeat(64), [(digest, header)], &[], &[], None);
        let mut bytes = vec![];
        entry.serialize_to(&mut bytes).unwrap();
        storage.next_direct_get(Ok(Some(bytes)));
        storage.next_get(result);

        // Pretend to be GCC.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(creator.clone(), &gcc, &cwd, &[], &[], &pool, None)
            .wait()
            .unwrap()
            .0;
        // The compiler invocation: no preprocessor runs before it.
        let obj = cwd.join("foo.o");
        let o = obj.clone();
        next_command_calls(&creator, move |_| {
            if o.is_dir() {
                fs::remove_dir_all(&o)?;
            }
            fs::write(&o, "compiled")?;
            Ok(MockChild::new(exit_status(0), "", ""))
        });
        before(&cwd);
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        let outcome = runtime.block_on(hasher.get_cached_or_compile(
            &service,
            None,
            creator,
            storage,
            arguments,
            cwd,
            vec![],
            CacheControl::Default,
            pool,
        ));
        (outcome, obj, f, runtime)
    }

    /// A direct-mode entry that names a result that is no longer in the cache:
    /// the compile runs, and its result is stored.
    #[test]
    fn a_direct_hit_whose_result_is_gone_compiles() {
        let (outcome, obj, _dir, _runtime) = compile_after_a_direct_hit(Ok(Cache::Miss), |_| {});
        let (cached, res) = outcome.expect("a direct hit whose result is gone must compile");
        match cached {
            CompileResult::CacheMiss(MissType::Normal, DistType::NoDist, _, _, f) => {
                f.wait().expect("the result is stored");
            }
            _ => panic!("Unexpected compile result: {:?}", cached),
        }
        assert_eq!(exit_status(0), res.status);
        assert_eq!(fs::read(&obj).unwrap(), b"compiled");
    }

    /// A direct hit whose outputs cannot be written (here the object path is a
    /// folder) is a miss and a compile, never a failed build.
    #[test]
    fn a_direct_hit_that_cannot_write_its_outputs_compiles() {
        let mut entry = CacheWrite::new();
        entry.put_object("obj", &mut &b"cached"[..], None).unwrap();
        let result = Ok(Cache::Hit(to_cache_read(entry)));
        let (outcome, obj, _dir, _runtime) = compile_after_a_direct_hit(result, |cwd| {
            fs::create_dir_all(cwd.join("foo.o/inside")).unwrap();
        });
        let (cached, res) = outcome.expect("a direct hit that cannot write must compile");
        match cached {
            CompileResult::CacheMiss(MissType::CacheReadError, DistType::NoDist, _, _, f) => {
                let _ = f.wait();
            }
            _ => panic!("Unexpected compile result: {:?}", cached),
        }
        assert_eq!(exit_status(0), res.status);
        assert_eq!(fs::read(&obj).unwrap(), b"compiled");
    }

    #[test]
    fn test_c_preprocessing_consistent() {
        // Must contain all possible values from `Language`.
        // Cannot use `enum_iterator` because it adds macro to the real enum,
        // and we don't want to add additional dependencies.
        let languages = vec![
            Language::AssemblerToPreprocess,
            Language::Assembler,
            Language::C,
            Language::Cxx,
            Language::GenericHeader,
            Language::CHeader,
            Language::CPreprocessed,
            Language::CxxHeader,
            Language::CxxPreprocessed,
            Language::ObjectiveC,
            Language::ObjectiveCHeader,
            Language::ObjectiveCPreprocessed,
            Language::ObjectiveCxx,
            Language::ObjectiveCxxPreprocessed,
            Language::ObjectiveCxxHeader,
            Language::Cuda,
            Language::CudaFE,
            Language::Ptx,
            Language::Cubin,
            Language::Rust,
            Language::Hip,
            Language::LlvmIr,
        ];

        assert_eq!(
            languages.len(),
            EXPECTED_LANGUAGE_COUNT,
            "update the list of supported languages"
        );

        for lang in languages {
            let maybe_processed = lang.to_c_preprocessed_language();

            if let Some(processed) = maybe_processed {
                assert!(
                    !processed.needs_c_preprocessing(),
                    "{:?} should not need preprocessing - it is a result of {:?} processing",
                    processed,
                    lang
                );
            }

            if !lang.needs_c_preprocessing() {
                assert!(
                    maybe_processed.is_none(),
                    "{:?} should not be processed, but it produces the {:?} as a C preprocessing result",
                    lang,
                    maybe_processed
                );

                assert!(
                    !lang.is_c_like_header(),
                    "{:?} should not be processed, but it is a C-like header and can be used as preprocessor input",
                    lang
                );
            }
        }
    }

    #[test]
    fn test_detect_compiler_kind_gcc() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        next_command(
            &creator,
            Ok(MockChild::new(
                exit_status(1),
                "",
                "gcc: error: unrecognized command-line option '-vV'; did you mean '-v'?",
            )),
        );
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "\n\ncompiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = detect_compiler(creator, &f.bins[0], f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::C(CCompilerKind::Gcc), c.kind());
    }

    #[test]
    fn test_detect_compiler_kind_clang() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        next_command(
            &creator,
            Ok(MockChild::new(
                exit_status(1),
                "",
                "clang: error: unknown argument: '-vV'",
            )),
        );
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=clang\n", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = detect_compiler(creator, &f.bins[0], f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::C(CCompilerKind::Clang), c.kind());
    }

    #[test]
    fn test_detect_compiler_assembler_probes() {
        let f = TestFixture::new();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        for (kind, integrated_as) in [("gcc", false), ("clang", true)] {
            let compiler = f.mk_bin(kind).unwrap();
            let creator = new_creator();
            next_command(
                &creator,
                Ok(MockChild::new(
                    exit_status(0),
                    format!("compiler_id={}", kind),
                    "",
                )),
            );
            for (probe, output) in [
                ("-Wa,--version", "GNU assembler (GNU Binutils) 2.42"),
                ("-print-prog-name=as", "as"),
            ] {
                next_command_calls(&creator, move |args| {
                    assert!(args.iter().any(|arg| arg == probe), "{:?}", args);
                    // Clang answers for its own integrated assembler unless that
                    // one is turned off; gcc has none to turn off.
                    assert_eq!(
                        integrated_as,
                        args.iter().any(|arg| arg == "-fno-integrated-as"),
                        "{:?}",
                        args
                    );
                    Ok(MockChild::new(exit_status(0), output, ""))
                });
            }
            detect_compiler(creator, &compiler, f.tempdir.path(), &[], &[], pool, None)
                .wait()
                .unwrap();
        }
    }

    #[test]
    fn test_assembler_path_relative_path_entry_uses_client_cwd() {
        let f = TestFixture::new();
        let runtime = single_threaded_runtime();
        let creator = new_creator();
        let assembler = mk_bin(f.tempdir.path(), "tools/as").unwrap();
        next_command(&creator, Ok(MockChild::new(exit_status(0), "as\n", "")));
        let env = vec![(OsString::from("PATH"), OsString::from("tools"))];
        let found = runtime
            .block_on(assembler_path(
                &creator,
                Path::new("gcc"),
                &[],
                f.tempdir.path(),
                &env,
            ))
            .unwrap();
        assert_eq!(assembler, found.canonicalize().unwrap());
    }

    #[test]
    fn test_detect_compiler_must_be_clang() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let clang = f.mk_bin("clang").unwrap();
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=clang\n", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = detect_compiler(creator, &clang, f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::C(CCompilerKind::Clang), c.kind());
    }

    #[test]
    fn test_detect_compiler_vv_clang() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "clang: 13\n", "")),
        );
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=clang\n", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = detect_compiler(creator, &f.bins[0], f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::C(CCompilerKind::Clang), c.kind());
    }

    #[test]
    fn test_detect_compiler_kind_msvc() {
        drop(env_logger::try_init());
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let f = TestFixture::new();
        let srcfile = f.touch("test.h").unwrap();
        let mut s = srcfile.to_str().unwrap();
        if s.starts_with("\\\\?\\") {
            s = &s[4..];
        }
        let prefix = String::from("blah: ");
        let stderr = format!("{}{}\r\n", prefix, s);
        // Compiler detection output
        next_command(
            &creator,
            Ok(MockChild::new(
                exit_status(1),
                "",
                "msvc-error: unknown argument: '-vV'",
            )),
        );
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "\ncompiler_id=msvc\n", "")),
        );
        // showincludes prefix detection output
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), String::new(), stderr)),
        );
        let c = detect_compiler(creator, &f.bins[0], f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::C(CCompilerKind::Msvc), c.kind());
    }

    #[test]
    fn test_detect_compiler_kind_nvcc() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        next_command(&creator, Ok(MockChild::new(exit_status(1), "", "no -vV")));
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=nvcc\n", "")),
        );
        let c = detect_compiler(creator, &f.bins[0], f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::C(CCompilerKind::Nvcc), c.kind());
    }

    #[test]
    fn test_detect_compiler_kind_nvhpc() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        next_command(&creator, Ok(MockChild::new(exit_status(1), "", "no -vV")));
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=nvhpc\n", "")),
        );
        let c = detect_compiler(creator, &f.bins[0], f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::C(CCompilerKind::Nvhpc), c.kind());
    }

    #[test]
    fn test_detect_compiler_kind_rustc() {
        let f = TestFixture::new();
        // Windows uses bin, everything else uses lib. Just create both.
        fs::create_dir(f.tempdir.path().join("lib")).unwrap();
        fs::create_dir(f.tempdir.path().join("bin")).unwrap();
        let rustc = f.mk_bin("rustc.exe").unwrap();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        populate_rustc_command_mock(&creator, &f);
        let c = detect_compiler(creator, &rustc, f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::Rust, c.kind());
    }

    #[test]
    fn test_is_rustc_like() {
        assert!(is_rustc_like("rustc"));
        assert!(is_rustc_like("rustc.exe"));
        assert!(is_rustc_like("/path/to/rustc.exe"));
        assert!(is_rustc_like("/path/to/rustc"));
        assert!(is_rustc_like("/PATH/TO/RUSTC.EXE"));
        assert!(is_rustc_like("/Path/To/RustC.Exe"));
        assert!(is_rustc_like("/path/to/clippy-driver"));
        assert!(is_rustc_like("/path/to/clippy-driver.exe"));
        assert!(is_rustc_like("/PATH/TO/CLIPPY-DRIVER.EXE"));
        assert!(is_rustc_like("/Path/To/Clippy-Driver.Exe"));
        assert!(!is_rustc_like("rust"));
        assert!(!is_rustc_like("RUST"));
    }

    fn populate_rustc_command_mock(
        creator: &Arc<std::sync::Mutex<MockCommandCreator>>,
        f: &TestFixture,
    ) {
        // rustc --vV
        next_command(
            creator,
            Ok(MockChild::new(
                exit_status(0),
                "\
rustc 1.27.0 (3eda71b00 2018-06-19)
binary: rustc
commit-hash: 3eda71b00ad48d7bf4eef4c443e7f611fd061418
commit-date: 2018-06-19
host: x86_64-unknown-linux-gnu
release: 1.27.0
LLVM version: 6.0",
                "",
            )),
        );
        // rustc --print=sysroot --print=target-libdir
        let sysroot = f.tempdir.path().to_str().unwrap();
        let sysroot_and_target_libdir =
            format!("{sysroot}\n{sysroot}/lib/rustlib/x86_64-unknown-linux-gnu/lib");
        for _ in 0..3 {
            next_command(
                creator,
                Ok(MockChild::new(
                    exit_status(0),
                    &sysroot_and_target_libdir,
                    "",
                )),
            );
        }
    }

    #[test]
    fn test_detect_compiler_kind_rustc_workspace_wrapper() {
        let f = TestFixture::new();
        // Windows uses bin, everything else uses lib. Just create both.
        fs::create_dir(f.tempdir.path().join("lib")).unwrap();
        fs::create_dir(f.tempdir.path().join("bin")).unwrap();
        let rustc = f.mk_bin("rustc-workspace-wrapper").unwrap();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        populate_rustc_command_mock(&creator, &f);
        let c = detect_compiler(
            creator,
            &rustc,
            f.tempdir.path(),
            // Specifying an extension tests the ignoring
            &[OsString::from("rustc.exe")],
            &[(OsString::from("CARGO"), OsString::from("CARGO"))],
            pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        assert_eq!(CompilerKind::Rust, c.kind());

        // Test we don't detect rustc if the first arg is not rustc
        let creator = new_creator();
        next_command(&creator, Ok(MockChild::new(exit_status(1), "", "no -vV")));
        populate_rustc_command_mock(&creator, &f);
        assert!(
            detect_compiler(
                creator,
                &rustc,
                f.tempdir.path(),
                &[OsString::from("not-rustc")],
                &[(OsString::from("CARGO"), OsString::from("CARGO"))],
                pool,
                None,
            )
            .wait()
            .is_err()
        );

        // Test we detect rustc if the CARGO env is not defined
        let creator = new_creator();
        populate_rustc_command_mock(&creator, &f);
        assert!(
            detect_compiler(
                creator,
                &rustc,
                f.tempdir.path(),
                &[OsString::from("rustc")],
                &[],
                pool,
                None,
            )
            .wait()
            .is_ok()
        );
    }

    #[test]
    fn test_detect_compiler_kind_diab() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        next_command(&creator, Ok(MockChild::new(exit_status(1), "", "no -vV")));
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "\ncompiler_id=diab\n", "")),
        );
        let c = detect_compiler(creator, &f.bins[0], f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        assert_eq!(CompilerKind::C(CCompilerKind::Diab), c.kind());
    }

    #[test]
    fn test_detect_compiler_kind_unknown() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        next_command(&creator, Ok(MockChild::new(exit_status(1), "", "no -vV")));
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "something", "")),
        );
        assert!(
            detect_compiler(
                creator,
                "/foo/bar".as_ref(),
                f.tempdir.path(),
                &[],
                &[],
                pool,
                None
            )
            .wait()
            .is_err()
        );
    }

    #[test]
    fn test_detect_compiler_kind_process_fail() {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        next_command(&creator, Ok(MockChild::new(exit_status(1), "", "no -vV")));
        next_command(&creator, Ok(MockChild::new(exit_status(1), "", "")));
        assert!(
            detect_compiler(
                creator,
                "/foo/bar".as_ref(),
                f.tempdir.path(),
                &[],
                &[],
                pool,
                None
            )
            .wait()
            .is_err()
        );
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    fn test_compiler_version_affects_hash(preprocessor_cache_mode: bool) {
        let f = TestFixture::new();
        let clang = f.mk_bin("clang").unwrap();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let cwd = f.tempdir.path();
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();

        let results: Vec<_> = [11, 12]
            .iter()
            .map(|version| {
                let output = format!("compiler_id=clang\ncompiler_version=\"{}.0.0\"", version);
                next_command(&creator, Ok(MockChild::new(exit_status(0), output, "")));
                next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
                let c = detect_compiler(
                    creator.clone(),
                    &clang,
                    f.tempdir.path(),
                    &[],
                    &[],
                    pool,
                    None,
                )
                .wait()
                .unwrap()
                .0;
                next_command(
                    &creator,
                    Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
                );
                let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
                    CompilerArguments::Ok(h) => h,
                    o => panic!("Bad result from parse_arguments: {:?}", o),
                };
                hasher
                    .generate_hash_key(
                        &creator,
                        cwd.to_path_buf(),
                        vec![],
                        false,
                        pool,
                        false,
                        Arc::new(MockStorage::new(None, preprocessor_cache_mode)),
                        CacheControl::Default,
                    )
                    .wait()
                    .unwrap()
            })
            .collect();
        assert_eq!(results.len(), 2);
        assert_ne!(results[0].key, results[1].key);
    }

    /// A storage that cannot give a direct-mode entry must not fail the compile: the lookup is
    /// a miss, and the compile goes on to the preprocessor.
    #[test]
    fn a_fault_in_the_direct_get_is_a_miss() {
        let f = TestFixture::new();
        let clang = f.mk_bin("clang").unwrap();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let cwd = f.tempdir.path();
        // The direct-mode key needs the input file.
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();
        let output = "compiler_id=clang\ncompiler_version=\"16.0.0\"";
        next_command(&creator, Ok(MockChild::new(exit_status(0), output, "")));
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = detect_compiler(creator.clone(), &clang, cwd, &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
        );
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        let storage = MockStorage::new(None, true);
        storage.next_direct_get(Err(anyhow!("the store cannot read the entry")));
        let result = hasher
            .generate_hash_key(
                &creator,
                cwd.to_path_buf(),
                vec![],
                false,
                pool,
                false,
                Arc::new(storage),
                CacheControl::Default,
            )
            .wait()
            .expect("a fault of the direct get must be a miss");
        assert!(result.compilation.is_locally_preprocessed());
        assert_eq!(result.direct_cache_type, DirectCacheType::Miss);
    }

    /// Hash a compile of `foo.c` (it includes `h.h`) with clang, direct mode on, the arguments
    /// `arguments` and the variables `env`. The preprocessor output names `h.h`, so an allowed
    /// compile writes a direct entry. `prepare` gets the storage and the folder of the compile
    /// before the hash. Returns the storage, which kept what it saw.
    #[cfg(unix)]
    fn direct_compile(
        arguments: Vec<OsString>,
        env: Vec<(OsString, OsString)>,
        prepare: impl FnOnce(&MockStorage, &Path),
    ) -> Arc<MockStorage> {
        // A clock well after the files were written, so that no include is too new.
        let later = std::time::SystemTime::now() + Duration::from_secs(3600);
        direct_compile_at(later, arguments, env, prepare)
    }

    /// As [`direct_compile`], with the clock of the digest memo at `now`.
    #[cfg(unix)]
    fn direct_compile_at(
        now: std::time::SystemTime,
        arguments: Vec<OsString>,
        env: Vec<(OsString, OsString)>,
        prepare: impl FnOnce(&MockStorage, &Path),
    ) -> Arc<MockStorage> {
        let text = |header: &Path| format!("# 1 \"{}\"\nint h;\n", header.display());
        let (result, storage, _) = direct_run(now, arguments, env, prepare, text);
        result.unwrap();
        storage
    }

    /// As [`direct_compile_at`], with the preprocessed text `text` of the header path. It gives
    /// the result of `generate_hash_key` and the arguments of the preprocessor run.
    #[cfg(unix)]
    fn direct_run(
        now: std::time::SystemTime,
        arguments: Vec<OsString>,
        env: Vec<(OsString, OsString)>,
        prepare: impl FnOnce(&MockStorage, &Path),
        text: impl FnOnce(&Path) -> String,
    ) -> (
        Result<HashResult<Arc<std::sync::Mutex<MockCommandCreator>>>>,
        Arc<MockStorage>,
        Vec<OsString>,
    ) {
        let f = TestFixture::new();
        let clang = f.mk_bin("clang").unwrap();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let cwd = f.tempdir.path();
        std::fs::write(cwd.join("foo.c"), "#include \"h.h\"\n").unwrap();
        let header = cwd.join("h.h");
        std::fs::write(&header, "int h;\n").unwrap();
        let output = "compiler_id=clang\ncompiler_version=\"16.0.0\"";
        next_command(&creator, Ok(MockChild::new(exit_status(0), output, "")));
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = detect_compiler(creator.clone(), &clang, cwd, &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        let text = text(&header);
        let preprocessor_args = Arc::new(std::sync::Mutex::new(vec![]));
        let seen = preprocessor_args.clone();
        next_command_calls(&creator, move |args| {
            *seen.lock().unwrap() = args.to_vec();
            Ok(MockChild::new(exit_status(0), text.clone(), ""))
        });
        let mut hasher = match c.parse_arguments(&arguments, cwd, &env) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        let clock = FixedClock(now);
        let digests = FileDigests::new(crate::compiler::MAX_FILE_DIGESTS, Arc::new(clock));
        let storage = MockStorage::new(None, true).with_file_digests(Arc::new(digests));
        prepare(&storage, cwd);
        let storage = Arc::new(storage);
        let result = hasher
            .generate_hash_key(
                &creator,
                cwd.to_path_buf(),
                env,
                false,
                pool,
                false,
                storage.clone(),
                CacheControl::Default,
            )
            .wait();
        let preprocessor_args = preprocessor_args.lock().unwrap().clone();
        (result, storage, preprocessor_args)
    }

    /// IN-02: preprocessed text that direct mode cannot read (it ends inside a line marker) is
    /// no failed compile: the entry is refused, and the compile goes on with the normal key.
    #[test]
    #[cfg(unix)]
    fn a_text_that_direct_mode_cannot_read_is_no_failure() {
        let later = std::time::SystemTime::now() + Duration::from_secs(3600);
        // The scan reads a marker that has 8 bytes or more after its `#`.
        let text = |header: &Path| format!("# 1 \"{}\"\nint h;\n# 2        \"", header.display());
        let args = ovec!["-c", "foo.c", "-o", "foo.o"];
        let (result, storage, preprocessor_args) = direct_run(later, args, vec![], |_, _| {}, text);
        assert!(result.is_ok(), "{:?}", result.err());
        assert!(
            preprocessor_args.iter().any(|arg| arg == "-dI"),
            "a direct compile echoes its includes: {preprocessor_args:?}"
        );
        let refused =
            DirectOutcome::EntryRefused(crate::compiler::direct_rules::INCLUDE_NOT_MODELLED);
        assert_eq!(storage.direct_outcomes(), [DirectOutcome::NoEntry, refused]);
        assert!(storage.direct_puts().is_empty());
    }

    /// IN-02: a direct key that cannot be made (the source cannot be read as a file) is a
    /// direct fault, not a failed compile: no lookup, and the compile goes on.
    #[test]
    #[cfg(unix)]
    fn a_direct_key_that_cannot_be_made_is_a_fault() {
        let later = std::time::SystemTime::now() + Duration::from_secs(3600);
        let text = |header: &Path| format!("# 1 \"{}\"\nint h;\n", header.display());
        let args = ovec!["-c", "foo.c", "-o", "foo.o"];
        let unreadable = |_: &MockStorage, cwd: &Path| {
            std::fs::remove_file(cwd.join("foo.c")).unwrap();
            std::fs::create_dir(cwd.join("foo.c")).unwrap();
        };
        let (result, storage, preprocessor_args) =
            direct_run(later, args, vec![], unreadable, text);
        assert!(result.is_ok(), "{:?}", result.err());
        // With no key, the compile preprocesses as with direct mode off (no include echoes).
        assert!(
            !preprocessor_args.iter().any(|arg| arg == "-dI"),
            "{preprocessor_args:?}"
        );
        assert_eq!(storage.direct_outcomes(), [DirectOutcome::Fault]);
        assert_eq!(storage.direct_gets_made(), 0);
        assert!(storage.direct_puts().is_empty());
    }

    /// The positive control of the direct outcomes: a compile with no entry reads one, records
    /// `NoEntry` and writes an entry.
    #[test]
    #[cfg(unix)]
    fn a_compile_with_no_entry_is_counted() {
        let storage = direct_compile(ovec!["-c", "foo.c", "-o", "foo.o"], vec![], |_, _| {});
        assert_eq!(storage.direct_outcomes(), [DirectOutcome::NoEntry]);
        assert_eq!(storage.direct_gets_made(), 1);
        assert_eq!(storage.direct_puts().len(), 1);
    }

    /// D-04, D-11: a fault of the direct get is a miss, and it is counted as a fault.
    #[test]
    #[cfg(unix)]
    fn a_direct_fault_is_counted() {
        let storage = direct_compile(ovec!["-c", "foo.c", "-o", "foo.o"], vec![], |s, _| {
            s.next_direct_get(Err(anyhow!("the store cannot read the entry")));
        });
        assert_eq!(storage.direct_outcomes(), [DirectOutcome::Fault]);
    }

    /// An entry that cannot be read is a miss with no entry.
    #[test]
    #[cfg(unix)]
    fn an_unreadable_entry_is_counted_as_no_entry() {
        let storage = direct_compile(ovec!["-c", "foo.c", "-o", "foo.o"], vec![], |s, _| {
            s.next_direct_get(Ok(Some(b"not an entry".to_vec())));
        });
        assert_eq!(storage.direct_outcomes(), [DirectOutcome::NoEntry]);
    }

    /// A rule after the preprocessor (here an include that is newer than the start of the
    /// compile) records `EntryRefused` with its rule after the lookup outcome, and no entry is
    /// written.
    #[test]
    #[cfg(unix)]
    fn a_refusal_after_the_preprocessor_is_counted_by_its_rule() {
        let epoch = std::time::SystemTime::UNIX_EPOCH;
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let storage = direct_compile_at(epoch, arguments, vec![], |_, _| {});
        let too_new = DirectOutcome::EntryRefused(crate::compiler::direct_rules::TOO_NEW);
        assert_eq!(storage.direct_outcomes(), [DirectOutcome::NoEntry, too_new]);
        assert!(storage.direct_puts().is_empty());
    }

    /// `SCCACHE_DIRECT=false` refuses direct mode before the lookup: no read, no write, and
    /// one `NotAllowed` with the rule `off`.
    #[test]
    #[cfg(unix)]
    fn a_refusal_before_the_lookup_is_counted() {
        use crate::compiler::direct_rules::{DEPENDENCY_ENV, OFF};
        let cases = [
            ("SCCACHE_DIRECT", "false", OFF),
            // WR-05: GCC writes these dependency files while it preprocesses.
            ("DEPENDENCIES_OUTPUT", "foo.d", DEPENDENCY_ENV),
            ("SUNPRO_DEPENDENCIES", "foo.d foo.o", DEPENDENCY_ENV),
        ];
        for (name, value, rule) in cases {
            let env = vec![(name.into(), value.into())];
            let storage = direct_compile(ovec!["-c", "foo.c", "-o", "foo.o"], env, |_, _| {});
            assert_eq!(
                storage.direct_outcomes(),
                [DirectOutcome::NotAllowed(rule)],
                "{name}"
            );
            assert_eq!(storage.direct_gets_made(), 0, "{name}");
            assert!(storage.direct_puts().is_empty(), "{name}");
        }
    }

    /// D-05: each rule of the arguments refuses direct mode before the lookup, so the
    /// compile neither reads nor writes a direct entry, and it records `NotAllowed` with its
    /// rule one time. The first case is the positive control.
    #[test]
    #[cfg(unix)]
    fn each_refused_compile_skips_the_read_and_the_write() {
        use crate::compiler::direct_rules::{FLAG, PCH, TIME_MACRO};
        let storage = direct_compile(ovec!["-c", "foo.c", "-o", "foo.o"], vec![], |_, _| {});
        assert_eq!(storage.direct_gets_made(), 1, "the positive control reads");
        assert_eq!(
            storage.direct_puts().len(),
            1,
            "the positive control writes"
        );

        let pch = |_: &MockStorage, cwd: &Path| {
            std::fs::write(cwd.join("cfg.h"), "#define CFG 1\n").unwrap();
            std::fs::write(cwd.join("cfg.h.gch"), "").unwrap();
        };
        let cases: [(Vec<OsString>, &str); 7] = [
            (ovec!["-ansi", "-c", "foo.c", "-o", "foo.o"], FLAG),
            (
                ovec!["-Xclang", "-include-pch", "-Xclang", "x.pch", "-c", "foo.c"],
                FLAG,
            ),
            (
                ovec!["-include-pch", "x.pch", "-c", "foo.c", "-o", "foo.o"],
                FLAG,
            ),
            (ovec!["-fpch-instantiate-templates", "-c", "foo.c"], FLAG),
            (
                ovec!["-x", "c-header", "-c", "foo.c", "-o", "foo.pch"],
                FLAG,
            ),
            (
                ovec!["-DSTAMP=__TIME__", "-c", "foo.c", "-o", "foo.o"],
                TIME_MACRO,
            ),
            (
                ovec!["-include", "cfg.h", "-c", "foo.c", "-o", "foo.o"],
                PCH,
            ),
        ];
        for (arguments, rule) in cases {
            let what = format!("{arguments:?}");
            let storage = if rule == PCH {
                direct_compile(arguments, vec![], pch)
            } else {
                direct_compile(arguments, vec![], |_, _| {})
            };
            assert_eq!(storage.direct_gets_made(), 0, "{what} reads no entry");
            assert!(storage.direct_puts().is_empty(), "{what} writes no entry");
            let refused = DirectOutcome::NotAllowed(rule);
            assert_eq!(storage.direct_outcomes(), [refused], "{what}");
        }
    }

    /// A [`FileClock`] that stays at one time.
    #[cfg(unix)]
    struct FixedClock(std::time::SystemTime);

    #[cfg(unix)]
    impl FileClock for FixedClock {
        fn now(&self) -> std::time::SystemTime {
            self.0
        }
    }

    /// The second of [`twice_with`]: its result, the key of the first hash, and the
    /// storage that saw both.
    #[cfg(unix)]
    struct SecondHash {
        result: Result<HashResult<Arc<std::sync::Mutex<MockCommandCreator>>>>,
        first_key: String,
        storage: Arc<MockStorage>,
        /// The mock commands that nobody ran: a preprocessor that did not run leaves its own.
        commands_left: usize,
    }

    /// Two hashes of a compile of `foo.c` (it includes `h.h`) in one folder, with direct mode
    /// on. The first finds no entry and writes one; the second gets that entry from its direct
    /// get, with verify mode as `verify`. The preprocessor of the second gives what `second`
    /// makes from the folder of the compile, when it starts (after the direct key was made).
    #[cfg(unix)]
    fn twice_with(
        verify: bool,
        second: impl FnOnce(&Path) -> Result<MockChild> + Send + 'static,
    ) -> SecondHash {
        let f = TestFixture::new();
        let clang = f.mk_bin("clang").unwrap();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let cwd = f.tempdir.path();
        std::fs::write(cwd.join("foo.c"), "#include \"h.h\"\n").unwrap();
        let header = cwd.join("h.h");
        std::fs::write(&header, "int h;\n").unwrap();
        let output = "compiler_id=clang\ncompiler_version=\"16.0.0\"";
        next_command(&creator, Ok(MockChild::new(exit_status(0), output, "")));
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = detect_compiler(creator.clone(), &clang, cwd, &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let later = std::time::SystemTime::now() + Duration::from_secs(3600);
        let digests = Arc::new(FileDigests::new(
            crate::compiler::MAX_FILE_DIGESTS,
            Arc::new(FixedClock(later)),
        ));
        let hash = |storage: &Arc<MockStorage>| {
            let mut hasher = match c.parse_arguments(&arguments, cwd, &[]) {
                CompilerArguments::Ok(h) => h,
                o => panic!("Bad result from parse_arguments: {:?}", o),
            };
            hasher
                .generate_hash_key(
                    &creator,
                    cwd.to_path_buf(),
                    vec![],
                    false,
                    pool,
                    false,
                    storage.clone(),
                    CacheControl::Default,
                )
                .wait()
        };
        let text = format!("# 1 \"{}\"\nint h;\n", header.display());
        next_command(&creator, Ok(MockChild::new(exit_status(0), text, "")));
        let first = Arc::new(MockStorage::new(None, true).with_file_digests(digests.clone()));
        let first_key = hash(&first).unwrap().key;
        let [DirectWrite::Put(_, entry)] = &first.direct_writes()[..] else {
            panic!(
                "the first hash writes one entry: {:?}",
                first.direct_writes()
            );
        };

        let storage = MockStorage::new(None, true).with_file_digests(digests);
        let storage = Arc::new(if verify {
            storage.with_verify()
        } else {
            storage
        });
        storage.next_direct_get(Ok(Some(entry.clone())));
        let second = std::sync::Mutex::new(Some(second));
        let folder = cwd.to_path_buf();
        next_command_calls(&creator, move |_| {
            let second = second.lock().unwrap().take().expect("one preprocessor run");
            second(&folder)
        });
        let result = hash(&storage);
        let commands_left = creator.lock().unwrap().children.len();
        SecondHash {
            result,
            first_key,
            storage,
            commands_left,
        }
    }

    /// The text that the preprocessor gives for `foo.c` in [`twice_with`], with
    /// `extra` after it.
    #[cfg(unix)]
    fn preprocessed(extra: &str) -> impl FnOnce(&Path) -> Result<MockChild> {
        let extra = extra.to_owned();
        move |cwd| {
            let header = cwd.join("h.h");
            let text = format!("# 1 \"{}\"\nint h;\n{extra}", header.display());
            Ok(MockChild::new(exit_status(0), text, ""))
        }
    }

    /// D-02: with verify mode on, a found entry is checked: the preprocessor runs, its key is
    /// the entry's result key, so the outcome is `VerifyOk`, nothing is removed or written,
    /// and the compile uses the key of the preprocessor output.
    #[test]
    #[cfg(unix)]
    fn verify_uses_the_preprocessed_key() {
        let second = twice_with(true, preprocessed(""));
        let result = second.result.expect("the verified compile hashes");
        assert_eq!(
            result.key, second.first_key,
            "the same text gives the same key"
        );
        assert!(result.compilation.is_locally_preprocessed());
        assert_eq!(
            result.direct_cache_type,
            DirectCacheType::Verified {
                outcome: DirectOutcome::VerifyOk
            }
        );
        assert_eq!(second.storage.direct_outcomes(), [DirectOutcome::VerifyOk]);
        assert_eq!(
            second.storage.direct_writes(),
            [],
            "no remove, no new entry"
        );
        assert_eq!(second.commands_left, 0, "the preprocessor ran");
    }

    /// D-03: an entry whose result key is not the key of the preprocessor output is a
    /// mismatch: the compile uses the key of the output, the entry is removed, and a new entry
    /// for that key is written after the removal.
    #[test]
    #[cfg(unix)]
    fn verify_catches_a_wrong_entry() {
        let second = twice_with(true, preprocessed("int slicecache_verify_marker;\n"));
        let result = second.result.expect("the verified compile hashes");
        assert_ne!(result.key, second.first_key, "the new text gives a new key");
        assert!(result.compilation.is_locally_preprocessed());
        assert_eq!(
            result.direct_cache_type,
            DirectCacheType::Verified {
                outcome: DirectOutcome::VerifyMismatch
            }
        );
        assert_eq!(
            second.storage.direct_outcomes(),
            [DirectOutcome::VerifyMismatch]
        );
        let writes = second.storage.direct_writes();
        let [DirectWrite::Remove(removed), DirectWrite::Put(put, entry)] = &writes[..] else {
            panic!("a remove and then a put: {writes:?}");
        };
        assert_eq!(removed, put, "the new entry has the key of the removed one");
        let entry = PreprocessorCacheEntry::read(entry).unwrap();
        let keys: Vec<_> = entry.result_keys().collect();
        assert_eq!(
            keys,
            [result.key.as_str()],
            "the new entry names the new key"
        );
    }

    /// WR-01: a preprocessor that exits with an error for a found entry gives no key to
    /// compare, so the check failed; it is not a key mismatch. The entry would have given an
    /// object for a compile that fails (a gap of the model), so it is removed.
    #[test]
    #[cfg(unix)]
    fn verify_counts_a_failed_preprocessor_as_failed() {
        // A wait status with the exit code 1 (the low byte is the signal).
        let failed = |_: &Path| Ok(MockChild::new(exit_status(1 << 8), "", "error: gone"));
        let second = twice_with(true, failed);
        assert!(
            second.result.is_err(),
            "the compile fails as without the entry"
        );
        assert_eq!(
            second.storage.direct_outcomes(),
            [DirectOutcome::VerifyFailed]
        );
        let writes = second.storage.direct_writes();
        assert!(
            matches!(&writes[..], [DirectWrite::Remove(_)]),
            "the entry is removed: {writes:?}"
        );
    }

    /// WR-01: a preprocessor stopped by a signal (a killed compiler), or one that does not
    /// start, says nothing about the entry: the check failed, and the entry stays.
    #[test]
    #[cfg(unix)]
    fn verify_keeps_the_entry_of_a_killed_or_missing_preprocessor() {
        let killed = |_: &Path| Ok(MockChild::new(exit_status(9), "", ""));
        let not_started = |_: &Path| -> Result<MockChild> { Err(anyhow!("no such program")) };
        for second in [twice_with(true, killed), twice_with(true, not_started)] {
            assert!(second.result.is_err());
            assert_eq!(
                second.storage.direct_outcomes(),
                [DirectOutcome::VerifyFailed]
            );
            assert_eq!(second.storage.direct_writes(), [], "the entry stays");
        }
    }

    /// WR-01: another key because the source changed during the compile (CR-01) is no
    /// mismatch of the entry: the check failed, the entry stays, and no new entry is written.
    #[test]
    #[cfg(unix)]
    fn verify_counts_a_changed_source_as_failed() {
        let edited = |cwd: &Path| {
            std::fs::write(cwd.join("foo.c"), "#include \"h.h\"\nint edited;\n").unwrap();
            preprocessed("int edited;\n")(cwd)
        };
        let second = twice_with(true, edited);
        let result = second.result.expect("the verified compile hashes");
        assert_ne!(result.key, second.first_key);
        assert_eq!(
            result.direct_cache_type,
            DirectCacheType::Verified {
                outcome: DirectOutcome::VerifyFailed
            }
        );
        assert_eq!(
            second.storage.direct_outcomes(),
            [
                DirectOutcome::EntryRefused(direct_rules::TOO_NEW),
                DirectOutcome::VerifyFailed
            ]
        );
        assert_eq!(
            second.storage.direct_writes(),
            [],
            "no remove, no new entry"
        );
    }

    /// With verify mode off, a found entry is a direct hit and the preprocessor does not run.
    #[test]
    #[cfg(unix)]
    fn verify_off_keeps_the_direct_hit() {
        let second = twice_with(false, preprocessed(""));
        let result = second.result.expect("the direct hit hashes");
        assert_eq!(result.key, second.first_key);
        assert!(!result.compilation.is_locally_preprocessed());
        assert_eq!(result.direct_cache_type, DirectCacheType::Hit);
        assert_eq!(second.storage.direct_outcomes(), [DirectOutcome::Hit]);
        assert_eq!(second.storage.direct_writes(), []);
        assert_eq!(second.commands_left, 1, "the preprocessor did not run");
    }

    /// The racy-include rule takes the start of a compile from the clock of the storage's
    /// memo: with that clock before the mtime of an include, the include is too new and no
    /// direct entry is written; with it well after, the entry is written.
    #[test]
    #[cfg(unix)]
    fn the_start_of_a_compile_comes_from_the_injected_clock() {
        use std::os::unix::fs::MetadataExt;
        let direct_puts = |offset_from_header: i64| {
            let f = TestFixture::new();
            let clang = f.mk_bin("clang").unwrap();
            let creator = new_creator();
            let runtime = single_threaded_runtime();
            let pool = runtime.handle();
            let cwd = f.tempdir.path();
            std::fs::write(cwd.join("foo.c"), "#include \"h.h\"\n").unwrap();
            let header = cwd.join("h.h");
            std::fs::write(&header, "int h;\n").unwrap();
            let meta = std::fs::metadata(&header).unwrap();
            let ctime = std::time::SystemTime::UNIX_EPOCH
                + Duration::new(meta.ctime() as u64, meta.ctime_nsec() as u32);
            let changed = meta.modified().unwrap().max(ctime);
            let now = if offset_from_header < 0 {
                changed - Duration::from_secs(offset_from_header.unsigned_abs())
            } else {
                changed + Duration::from_secs(offset_from_header.unsigned_abs())
            };
            next_command(
                &creator,
                Ok(MockChild::new(
                    exit_status(0),
                    "compiler_id=clang\ncompiler_version=\"16.0.0\"",
                    "",
                )),
            );
            next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
            let c = detect_compiler(creator.clone(), &clang, cwd, &[], &[], pool, None)
                .wait()
                .unwrap()
                .0;
            let text = format!("# 1 \"{}\"\nint h;\n", header.display());
            next_command(&creator, Ok(MockChild::new(exit_status(0), text, "")));
            let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
            let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
                CompilerArguments::Ok(h) => h,
                o => panic!("Bad result from parse_arguments: {:?}", o),
            };
            let digests = Arc::new(FileDigests::new(10, Arc::new(FixedClock(now))));
            let storage = Arc::new(MockStorage::new(None, true).with_file_digests(digests));
            hasher
                .generate_hash_key(
                    &creator,
                    cwd.to_path_buf(),
                    vec![],
                    false,
                    pool,
                    false,
                    storage.clone(),
                    CacheControl::Default,
                )
                .wait()
                .unwrap();
            storage.direct_puts().len()
        };
        assert_eq!(direct_puts(3600), 1, "a settled include gives an entry");
        assert_eq!(
            direct_puts(-3600),
            0,
            "an include newer than the start gives none"
        );
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    fn test_multiarch_hash_covers_every_arch(preprocessor_cache_mode: bool) {
        let f = TestFixture::new();
        let clang = f.mk_bin("clang").unwrap();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let cwd = f.tempdir.path();
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();

        let key = |arguments: &[OsString], x86_64_output: &str, arm64_output: &str| {
            let creator = new_creator();
            next_command(
                &creator,
                Ok(MockChild::new(
                    exit_status(0),
                    "compiler_id=clang\ncompiler_version=\"16.0.0\"",
                    "",
                )),
            );
            next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
            let c = detect_compiler(
                creator.clone(),
                &clang,
                f.tempdir.path(),
                &[],
                &[],
                pool,
                None,
            )
            .wait()
            .unwrap()
            .0;
            let outputs = [
                ("x86_64", x86_64_output.to_owned()),
                ("arm64", arm64_output.to_owned()),
            ];
            for _ in 0..outputs.len() {
                let outputs = outputs.clone();
                next_command_calls(&creator, move |args| {
                    let output = outputs
                        .iter()
                        .find(|(arch, _)| args.iter().any(|a| a == arch))
                        .map(|(_, output)| output.clone())
                        .unwrap_or_default();
                    Ok(MockChild::new(exit_status(0), output, ""))
                });
            }
            let mut hasher = match c.parse_arguments(arguments, ".".as_ref(), &[]) {
                CompilerArguments::Ok(h) => h,
                o => panic!("Bad result from parse_arguments: {:?}", o),
            };
            hasher
                .generate_hash_key(
                    &creator,
                    cwd.to_path_buf(),
                    vec![],
                    false,
                    pool,
                    false,
                    Arc::new(MockStorage::new(None, preprocessor_cache_mode)),
                    CacheControl::Default,
                )
                .wait()
                .unwrap()
                .key
        };

        temp_env::with_var("SCCACHE_CACHE_MULTIARCH", Some("1"), || {
            let fat = ovec![
                "-arch", "x86_64", "-arch", "arm64", "-c", "foo.c", "-o", "foo.o"
            ];
            assert_eq!(
                key(&fat, "x86_64 code\n", "arm64 code\n"),
                key(&fat, "x86_64 code\n", "arm64 code\n")
            );
            assert_ne!(
                key(&fat, "x86_64 code\n", "arm64 code\n"),
                key(&fat, "x86_64 code\n", "arm64 code, changed\n")
            );
            assert_ne!(
                key(&fat, "x86_64 code\n", "arm64 code\n"),
                key(&fat, "x86_64 code, changed\n", "arm64 code\n")
            );
        });
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    fn test_assembler_affects_hash(preprocessor_cache_mode: bool) {
        let f = TestFixture::new();
        let clang = f.mk_bin("clang").unwrap();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let cwd = f.tempdir.path();
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();

        let key = |version: &str, path: &str, arguments: &[OsString]| {
            next_command(
                &creator,
                Ok(MockChild::new(
                    exit_status(0),
                    "compiler_id=clang\ncompiler_version=\"16.0.0\"",
                    "",
                )),
            );
            next_assembler(&creator, version, path);
            let c = detect_compiler(
                creator.clone(),
                &clang,
                f.tempdir.path(),
                &[],
                &[],
                pool,
                None,
            )
            .wait()
            .unwrap()
            .0;
            next_command(
                &creator,
                Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
            );
            let mut hasher = match c.parse_arguments(arguments, ".".as_ref(), &[]) {
                CompilerArguments::Ok(h) => h,
                o => panic!("Bad result from parse_arguments: {:?}", o),
            };
            hasher
                .generate_hash_key(
                    &creator,
                    cwd.to_path_buf(),
                    vec![],
                    false,
                    pool,
                    false,
                    Arc::new(MockStorage::new(None, preprocessor_cache_mode)),
                    CacheControl::Default,
                )
                .wait()
                .unwrap()
                .key
        };

        // Two assemblers reporting the same version, one of them a rebuild.
        let mk_as = |name, contents: &'static str| {
            mk_bin_contents(f.tempdir.path(), name, |mut f| {
                f.write_all(contents.as_bytes())
            })
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned()
        };
        let as1 = mk_as("as1", "assembler");
        let as2 = mk_as("as2", "assembler, rebuilt");
        let (as1, as2) = (as1.as_str(), as2.as_str());
        let version = "GNU assembler (GNU Binutils) 2.42";

        let external = ovec!["-c", "foo.c", "-o", "foo.o", "-fno-integrated-as"];
        assert_ne!(
            key(version, as1, &external),
            key("GNU assembler (GNU Binutils) 2.44", as1, &external)
        );
        assert_ne!(key(version, as1, &external), key(version, as2, &external));

        // With the integrated assembler, which is the default, no external
        // assembler runs and none of this is our business.
        let integrated = ovec!["-c", "foo.c", "-o", "foo.o"];
        assert_eq!(
            key(version, as1, &integrated),
            key("GNU assembler (GNU Binutils) 2.44", as2, &integrated)
        );
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    fn test_common_args_affects_hash(preprocessor_cache_mode: bool) {
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let output = "compiler_id=clang\ncompiler_version=\"16.0.0\"";
        let arguments = [
            ovec!["-c", "foo.c", "-o", "foo.o", "-DHELLO"],
            ovec!["-c", "foo.c", "-o", "foo.o", "-DHI"],
            ovec!["-c", "foo.c", "-o", "foo.o"],
        ];
        let cwd = f.tempdir.path();
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();

        let results: Vec<_> = arguments
            .iter()
            .map(|argument| {
                next_command(
                    &creator,
                    Ok(MockChild::new(
                        exit_status(1),
                        "",
                        "clang: error: unknown argument: '-vV'",
                    )),
                );
                next_command(&creator, Ok(MockChild::new(exit_status(0), output, "")));
                next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
                let c = detect_compiler(
                    creator.clone(),
                    &f.bins[0],
                    f.tempdir.path(),
                    &[],
                    &[],
                    pool,
                    None,
                )
                .wait()
                .unwrap()
                .0;
                next_command(
                    &creator,
                    Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
                );
                let mut hasher = match c.parse_arguments(argument, ".".as_ref(), &[]) {
                    CompilerArguments::Ok(h) => h,
                    o => panic!("Bad result from parse_arguments: {:?}", o),
                };
                hasher
                    .generate_hash_key(
                        &creator,
                        cwd.to_path_buf(),
                        vec![],
                        false,
                        pool,
                        false,
                        Arc::new(MockStorage::new(None, preprocessor_cache_mode)),
                        CacheControl::Default,
                    )
                    .wait()
                    .unwrap()
            })
            .collect();

        assert_eq!(results.len(), 3);
        assert_ne!(results[0].key, results[1].key);
        assert_ne!(results[1].key, results[2].key);
        assert_ne!(results[0].key, results[2].key);
    }

    /// Rule K in direct mode: two folders compile the same file with a path define in a basedir.
    /// The direct-mode key strips the basedirs, so a path define that reaches the object
    /// (here through `-g3`) must not lead folder two to the object of folder one.
    #[test_case(&[], "", Some(true) ; "an unused path define is a direct hit")]
    #[test_case(&["-g3"], "", None ; "a path define in macro debug info is no direct hit")]
    #[test_case(&["-grecord-gcc-switches"], "", None ; "a recorded path define is no direct hit")]
    #[test_case(&[], "#pragma message(ROOT)\n", Some(false) ; "a pragma that names a path define writes no entry")]
    fn direct_mode_does_not_share_a_path_define_that_reaches_the_object(
        flags: &[&str],
        pragma: &str,
        // `Some(shared)`: folder one looks up and misses, and folder two gets a direct hit
        // when shared. `None`: the flags alone stop direct mode in both folders.
        direct: Option<bool>,
    ) {
        drop(env_logger::try_init());
        let f = TestFixture::new();
        let creator = new_creator();
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let root = f.tempdir.path().canonicalize().unwrap();
        let folders = [root.join("one"), root.join("two")];
        for folder in &folders {
            fs::create_dir_all(folder).unwrap();
            fs::write(folder.join("foo.c"), "#include \"h.h\"\nint x;\n").unwrap();
            fs::write(folder.join("h.h"), "int h;\n").unwrap();
        }
        let basedirs = folders
            .iter()
            .map(|folder| format!("{}/", folder.display()).into_bytes())
            .collect();
        let storage: Arc<dyn Storage> = Arc::new(DiskCache::new(
            root.join("cache"),
            u64::MAX,
            &pool,
            PreprocessorCacheModeConfig {
                use_preprocessor_cache_mode: true,
                ..Default::default()
            },
            CacheMode::ReadWrite,
            basedirs,
        ));
        // The include file must be older than the compile to go into a direct-mode entry.
        std::thread::sleep(Duration::from_millis(50));
        let results: Vec<_> = folders
            .iter()
            .map(|folder| {
                next_command(
                    &creator,
                    Ok(MockChild::new(
                        exit_status(1),
                        "",
                        "clang: error: unknown argument: '-vV'",
                    )),
                );
                next_command(
                    &creator,
                    Ok(MockChild::new(
                        exit_status(0),
                        "compiler_id=clang\ncompiler_version=\"16.0.0\"",
                        "",
                    )),
                );
                next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
                let c = detect_compiler(
                    creator.clone(),
                    &f.bins[0],
                    folder,
                    &[],
                    &[],
                    &pool,
                    None,
                )
                .wait()
                .unwrap()
                .0;
                let dir = folder.display();
                next_command(
                    &creator,
                    Ok(MockChild::new(
                        exit_status(0),
                        format!(
                            "# 1 \"{dir}/foo.c\"\n#include \"h.h\"\n# 1 \"{dir}/h.h\" 1\nint h;\n# 2 \"{dir}/foo.c\" 2\n{pragma}int x;\n"
                        ),
                        "",
                    )),
                );
                if direct == Some(true) && folder == &folders[0] {
                    // The `-E -v` run of the shadow check, before folder one writes its entry.
                    let list = "#include \"...\" search starts here:\n\
                                #include <...> search starts here:\n /usr/include\n\
                                End of search list.\n";
                    next_command(&creator, Ok(MockChild::new(exit_status(0), "", list)));
                }
                let mut arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
                // Unquoted: the direct-mode key strips a basedir only right after the `=`.
                arguments.push(format!("-DROOT={dir}/a").into());
                arguments.extend(flags.iter().map(OsString::from));
                let mut hasher = match c.parse_arguments(&arguments, folder, &[]) {
                    CompilerArguments::Ok(h) => h,
                    o => panic!("Bad result from parse_arguments: {:?}", o),
                };
                runtime
                    .block_on(hasher.generate_hash_key(
                        &creator,
                        folder.clone(),
                        vec![],
                        false,
                        &pool,
                        false,
                        storage.clone(),
                        CacheControl::Default,
                    ))
                    .unwrap()
            })
            .collect();
        let types: Vec<_> = results.iter().map(|r| r.direct_cache_type).collect();
        match direct {
            Some(true) => {
                assert_eq!(types, [DirectCacheType::Miss, DirectCacheType::Hit]);
                assert_eq!(results[0].key, results[1].key);
            }
            Some(false) => {
                // Only the text keeps the defines as written: folder one looks up, but
                // writes no entry, so folder two misses too.
                assert_eq!(types, [DirectCacheType::Miss; 2]);
                assert_ne!(results[0].key, results[1].key);
            }
            None => {
                // Neither folder uses direct mode: the lookup and the entry are both skipped.
                assert_eq!(types, [DirectCacheType::NotAttempted; 2]);
                assert_ne!(results[0].key, results[1].key);
            }
        }
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    fn test_preprocessed_file_works_without_preprocessor_call(preprocessor_cache_mode: bool) {
        let f = TestFixture::new();
        let clang = f.mk_bin("clang").unwrap();
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let output = "compiler_id=clang\ncompiler_version=\"16.0.0\"";
        let cwd = f.tempdir.path();

        let results: Vec<_> = ["foo.c", "foo.i"]
            .iter()
            .map(|file| {
                let arguments = ovec!["-c", file, "-o", "foo.o"];

                // Write a dummy input file so the preprocessor cache mode can work
                std::fs::write(f.tempdir.path().join(file), "int foo(void) { return 0; }").unwrap();

                next_command(&creator, Ok(MockChild::new(exit_status(0), output, "")));
                next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
                let c = detect_compiler(
                    creator.clone(),
                    &clang,
                    f.tempdir.path(),
                    &[],
                    &[],
                    pool,
                    None,
                )
                .wait()
                .unwrap()
                .0;

                // Only run the preprocessor on the non-preprocessed file
                if !file.ends_with("i") {
                    next_command(
                        &creator,
                        Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
                    );
                }
                let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
                    CompilerArguments::Ok(h) => h,
                    o => panic!("Bad result from parse_arguments: {:?}", o),
                };
                hasher
                    .generate_hash_key(
                        &creator,
                        cwd.to_path_buf(),
                        vec![],
                        false,
                        pool,
                        false,
                        Arc::new(MockStorage::new(None, preprocessor_cache_mode)),
                        CacheControl::Default,
                    )
                    .wait()
                    .unwrap()
            })
            .collect();
        assert_eq!(results.len(), 2);
        assert_ne!(results[0].key, results[1].key);
    }

    #[test]
    fn test_get_compiler_info() {
        let creator = new_creator();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle();
        let f = TestFixture::new();
        // Pretend to be GCC.
        let gcc = f.mk_bin("gcc").unwrap();
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(creator, &gcc, f.tempdir.path(), &[], &[], pool, None)
            .wait()
            .unwrap()
            .0;
        // digest of an empty file.
        assert_eq!(CompilerKind::C(CCompilerKind::Gcc), c.kind());
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    fn test_compiler_get_cached_or_compile(preprocessor_cache_mode: bool) {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let storage = DiskCache::new(
            f.tempdir.path().join("cache"),
            u64::MAX,
            &pool,
            PreprocessorCacheModeConfig {
                use_preprocessor_cache_mode: preprocessor_cache_mode,
                ..Default::default()
            },
            CacheMode::ReadWrite,
            vec![],
        );
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();
        let storage = Arc::new(storage);
        let service = server::SccacheService::mock_with_storage(storage.clone(), pool.clone());

        // Pretend to be GCC.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(
            creator.clone(),
            &gcc,
            f.tempdir.path(),
            &[],
            &[],
            &pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        // The preprocessor invocation.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
        );
        // The compiler invocation.
        const COMPILER_STDOUT: &[u8] = b"compiler stdout";
        const COMPILER_STDERR: &[u8] = b"compiler stderr";
        let obj = f.tempdir.path().join("foo.o");
        let o = obj.clone();
        next_command_calls(&creator, move |_| {
            // Pretend to compile something.
            let mut f = File::create(&o)?;
            f.write_all(b"file contents")?;
            Ok(MockChild::new(
                exit_status(0),
                COMPILER_STDOUT,
                COMPILER_STDERR,
            ))
        });
        let cwd = f.tempdir.path();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        let (cached, res) = runtime
            .block_on(async {
                hasher
                    .get_cached_or_compile(
                        &service,
                        None,
                        creator.clone(),
                        storage.clone(),
                        arguments.clone(),
                        cwd.to_path_buf(),
                        vec![],
                        CacheControl::Default,
                        pool.clone(),
                    )
                    .await
            })
            .unwrap();
        // Ensure that the object file was created.
        assert!(fs::metadata(&obj).map(|m| m.len() > 0).unwrap());
        match cached {
            CompileResult::CacheMiss(MissType::Normal, DistType::NoDist, _, _, f) => {
                // wait on cache write future so we don't race with it!
                f.wait().unwrap();
            }
            _ => panic!("Unexpected compile result: {:?}", cached),
        }
        assert_eq!(exit_status(0), res.status);
        assert_eq!(COMPILER_STDOUT, res.stdout.as_slice());
        assert_eq!(COMPILER_STDERR, res.stderr.as_slice());
        // Now compile again, which should be a cache hit.
        fs::remove_file(&obj).unwrap();
        // The preprocessor invocation.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
        );
        // There should be no actual compiler invocation.
        let (cached, res) = runtime
            .block_on(async {
                hasher
                    .get_cached_or_compile(
                        &service,
                        None,
                        creator,
                        storage,
                        arguments,
                        cwd.to_path_buf(),
                        vec![],
                        CacheControl::Default,
                        pool,
                    )
                    .await
            })
            .unwrap();
        // Ensure that the object file was created.
        assert!(fs::metadata(&obj).map(|m| m.len() > 0).unwrap());
        let expected_direct = if preprocessor_cache_mode {
            DirectCacheType::Miss
        } else {
            DirectCacheType::NotAttempted
        };
        assert_eq!(
            CompileResult::CacheHit(Duration::new(0, 0), expected_direct),
            cached
        );
        assert_eq!(exit_status(0), res.status);
        assert_eq!(COMPILER_STDOUT, res.stdout.as_slice());
        assert_eq!(COMPILER_STDERR, res.stderr.as_slice());
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    #[cfg(feature = "dist-client")]
    fn test_compiler_get_cached_or_compile_dist(preprocessor_cache_mode: bool) {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let storage = DiskCache::new(
            f.tempdir.path().join("cache"),
            u64::MAX,
            &pool,
            PreprocessorCacheModeConfig {
                use_preprocessor_cache_mode: preprocessor_cache_mode,
                ..Default::default()
            },
            CacheMode::ReadWrite,
            vec![],
        );
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();
        let storage = Arc::new(storage);
        // Pretend to be GCC.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(
            creator.clone(),
            &gcc,
            f.tempdir.path(),
            &[],
            &[],
            &pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        // The preprocessor invocation.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
        );
        // The compiler invocation.
        const COMPILER_STDOUT: &[u8] = b"compiler stdout";
        const COMPILER_STDERR: &[u8] = b"compiler stderr";
        let obj = f.tempdir.path().join("foo.o");
        // Dist client will do the compilation
        let dist_client = test_dist::OneshotClient::new(
            0,
            COMPILER_STDOUT.to_owned(),
            COMPILER_STDERR.to_owned(),
        );
        let service = server::SccacheService::mock_with_dist_client(
            dist_client.clone(),
            storage.clone(),
            pool.clone(),
        );

        let cwd = f.tempdir.path();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        let (cached, res) = runtime
            .block_on(async {
                hasher
                    .get_cached_or_compile(
                        &service,
                        Some(dist_client.clone()),
                        creator.clone(),
                        storage.clone(),
                        arguments.clone(),
                        cwd.to_path_buf(),
                        vec![],
                        CacheControl::Default,
                        pool.clone(),
                    )
                    .await
            })
            .unwrap();
        // Ensure that the object file was created.
        assert!(fs::metadata(&obj).map(|m| m.len() > 0).unwrap());
        match cached {
            CompileResult::CacheMiss(MissType::Normal, DistType::Ok(_), _, _, f) => {
                // wait on cache write future so we don't race with it!
                f.wait().unwrap();
            }
            _ => panic!("Unexpected compile result: {:?}", cached),
        }
        assert_eq!(exit_status(0), res.status);
        assert_eq!(COMPILER_STDOUT, res.stdout.as_slice());
        assert_eq!(COMPILER_STDERR, res.stderr.as_slice());
        // Now compile again, which should be a cache hit.
        fs::remove_file(&obj).unwrap();
        // The preprocessor invocation.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
        );
        // There should be no actual compiler invocation.
        let (cached, res) = runtime
            .block_on(async {
                hasher
                    .get_cached_or_compile(
                        &service,
                        Some(dist_client.clone()),
                        creator,
                        storage,
                        arguments,
                        cwd.to_path_buf(),
                        vec![],
                        CacheControl::Default,
                        pool,
                    )
                    .await
            })
            .unwrap();
        // Ensure that the object file was created.
        assert!(fs::metadata(&obj).map(|m| m.len() > 0).unwrap());
        // The mock preprocessor output contains no include markers, so no
        // preprocessor cache entry is ever written: the direct lookup is
        // attempted (and misses) only when preprocessor cache mode is on.
        let expected_direct = if preprocessor_cache_mode {
            DirectCacheType::Miss
        } else {
            DirectCacheType::NotAttempted
        };
        assert_eq!(
            CompileResult::CacheHit(Duration::new(0, 0), expected_direct),
            cached
        );
        assert_eq!(exit_status(0), res.status);
        assert_eq!(COMPILER_STDOUT, res.stdout.as_slice());
        assert_eq!(COMPILER_STDERR, res.stderr.as_slice());
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    /// Test that a cache read that results in an error is treated as a cache
    /// miss.
    fn test_compiler_get_cached_or_compile_cache_error(preprocessor_cache_mode: bool) {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let storage = MockStorage::new(None, preprocessor_cache_mode);
        let storage: Arc<MockStorage> = Arc::new(storage);
        let service = server::SccacheService::mock_with_storage(storage.clone(), pool.clone());

        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();
        // Pretend to be GCC.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(
            creator.clone(),
            &gcc,
            f.tempdir.path(),
            &[],
            &[],
            &pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        // The preprocessor invocation.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
        );
        // The compiler invocation.
        const COMPILER_STDOUT: &[u8] = b"compiler stdout";
        const COMPILER_STDERR: &[u8] = b"compiler stderr";
        let obj = f.tempdir.path().join("foo.o");
        let o = obj.clone();
        next_command_calls(&creator, move |_| {
            // Pretend to compile something.
            let mut f = File::create(&o)?;
            f.write_all(b"file contents")?;
            Ok(MockChild::new(
                exit_status(0),
                COMPILER_STDOUT,
                COMPILER_STDERR,
            ))
        });
        let cwd = f.tempdir.path();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        // The cache will return an error.
        storage.next_get(Err(anyhow!("Some Error")));
        let (cached, res) = runtime
            .block_on(hasher.get_cached_or_compile(
                &service,
                None,
                creator,
                storage,
                arguments.clone(),
                cwd.to_path_buf(),
                vec![],
                CacheControl::Default,
                pool,
            ))
            .unwrap();
        // Ensure that the object file was created.
        assert!(fs::metadata(&obj).map(|m| m.len() > 0).unwrap());
        match cached {
            CompileResult::CacheMiss(MissType::CacheReadError, DistType::NoDist, _, _, f) => {
                // wait on cache write future so we don't race with it!
                let _ = f.wait();
            }
            _ => panic!("Unexpected compile result: {:?}", cached),
        }

        assert_eq!(exit_status(0), res.status);
        assert_eq!(COMPILER_STDOUT, res.stdout.as_slice());
        assert_eq!(COMPILER_STDERR, res.stderr.as_slice());
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    /// Test that cache read timing is recorded.
    fn test_compiler_get_cached_or_compile_cache_get_timing(preprocessor_cache_mode: bool) {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();
        // Make our storage wait 2ms for each get/put operation.
        let storage_delay = Duration::from_millis(2);
        let storage = MockStorage::new(Some(storage_delay), preprocessor_cache_mode);
        let storage: Arc<MockStorage> = Arc::new(storage);
        let service = server::SccacheService::mock_with_storage(storage.clone(), pool.clone());
        // Pretend to be GCC.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(
            creator.clone(),
            &gcc,
            f.tempdir.path(),
            &[],
            &[],
            &pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        // The preprocessor invocation.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
        );
        // The compiler invocation.
        const COMPILER_STDOUT: &[u8] = b"compiler stdout";
        const COMPILER_STDERR: &[u8] = b"compiler stderr";
        let obj_file: &[u8] = &[1, 2, 3, 4];
        // A cache entry to hand out
        let mut cachewrite = CacheWrite::new();
        cachewrite
            .put_stdout(COMPILER_STDOUT)
            .expect("Failed to store stdout");
        cachewrite
            .put_stderr(COMPILER_STDERR)
            .expect("Failed to store stderr");
        cachewrite
            .put_object("obj", &mut Cursor::new(obj_file), None)
            .expect("Failed to store cache object");
        let entry = cachewrite.finish().expect("Failed to finish cache entry");
        let entry = CacheRead::from(Cursor::new(entry)).expect("Failed to re-read cache entry");

        let cwd = f.tempdir.path();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        storage.next_get(Ok(Cache::Hit(entry)));
        let (cached, _res) = runtime
            .block_on(hasher.get_cached_or_compile(
                &service,
                None,
                creator,
                storage,
                arguments.clone(),
                cwd.to_path_buf(),
                vec![],
                CacheControl::Default,
                pool,
            ))
            .unwrap();
        match cached {
            CompileResult::CacheHit(duration, _) => {
                assert!(duration >= storage_delay);
            }
            _ => panic!("Unexpected compile result: {:?}", cached),
        }
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    fn test_compiler_get_cached_or_compile_force_recache(preprocessor_cache_mode: bool) {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle().clone();
        let storage = DiskCache::new(
            f.tempdir.path().join("cache"),
            u64::MAX,
            &pool,
            PreprocessorCacheModeConfig {
                use_preprocessor_cache_mode: preprocessor_cache_mode,
                ..Default::default()
            },
            CacheMode::ReadWrite,
            vec![],
        );
        let storage = Arc::new(storage);
        let service = server::SccacheService::mock_with_storage(storage.clone(), pool.clone());
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();
        // Pretend to be GCC.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(
            creator.clone(),
            &gcc,
            f.tempdir.path(),
            &[],
            &[],
            &pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        const COMPILER_STDOUT: &[u8] = b"compiler stdout";
        const COMPILER_STDERR: &[u8] = b"compiler stderr";
        // The compiler should be invoked twice, since we're forcing
        // recaching.
        let obj = f.tempdir.path().join("foo.o");
        for _ in 0..2 {
            // The preprocessor invocation.
            next_command(
                &creator,
                Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
            );
            // The compiler invocation.
            let o = obj.clone();
            next_command_calls(&creator, move |_| {
                // Pretend to compile something.
                let mut f = File::create(&o)?;
                f.write_all(b"file contents")?;
                Ok(MockChild::new(
                    exit_status(0),
                    COMPILER_STDOUT,
                    COMPILER_STDERR,
                ))
            });
        }
        let cwd = f.tempdir.path();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        let (cached, res) = runtime
            .block_on(async {
                hasher
                    .get_cached_or_compile(
                        &service,
                        None,
                        creator.clone(),
                        storage.clone(),
                        arguments.clone(),
                        cwd.to_path_buf(),
                        vec![],
                        CacheControl::Default,
                        pool.clone(),
                    )
                    .await
            })
            .unwrap();
        // Ensure that the object file was created.
        assert!(fs::metadata(&obj).map(|m| m.len() > 0).unwrap());
        match cached {
            CompileResult::CacheMiss(MissType::Normal, DistType::NoDist, _, _, f) => {
                // wait on cache write future so we don't race with it!
                f.wait().unwrap();
            }
            _ => panic!("Unexpected compile result: {:?}", cached),
        }
        assert_eq!(exit_status(0), res.status);
        assert_eq!(COMPILER_STDOUT, res.stdout.as_slice());
        assert_eq!(COMPILER_STDERR, res.stderr.as_slice());
        // Now compile again, but force recaching.
        fs::remove_file(&obj).unwrap();
        let (cached, res) = hasher
            .get_cached_or_compile(
                &service,
                None,
                creator,
                storage,
                arguments,
                cwd.to_path_buf(),
                vec![],
                CacheControl::ForceRecache,
                pool,
            )
            .wait()
            .unwrap();
        // Ensure that the object file was created.
        assert!(fs::metadata(&obj).map(|m| m.len() > 0).unwrap());
        match cached {
            CompileResult::CacheMiss(
                MissType::ForcedRecache,
                DistType::NoDist,
                _,
                DirectCacheType::NotAttempted,
                f,
            ) => {
                // wait on cache write future so we don't race with it!
                f.wait().unwrap();
            }
            _ => panic!("Unexpected compile result: {:?}", cached),
        }
        assert_eq!(exit_status(0), res.status);
        assert_eq!(COMPILER_STDOUT, res.stdout.as_slice());
        assert_eq!(COMPILER_STDERR, res.stderr.as_slice());
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    fn test_compiler_get_cached_or_compile_preprocessor_error(preprocessor_cache_mode: bool) {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = single_threaded_runtime();
        let pool = runtime.handle().clone();
        let storage = DiskCache::new(
            f.tempdir.path().join("cache"),
            u64::MAX,
            &pool,
            PreprocessorCacheModeConfig {
                use_preprocessor_cache_mode: preprocessor_cache_mode,
                ..Default::default()
            },
            CacheMode::ReadWrite,
            vec![],
        );
        let storage = Arc::new(storage);
        let service = server::SccacheService::mock_with_storage(storage.clone(), pool.clone());

        // Pretend to be GCC.  Also inject a fake object file that the subsequent
        // preprocessor failure should remove.
        let obj = f.tempdir.path().join("foo.o");
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();
        let o = obj.clone();
        next_command_calls(&creator, move |_| {
            let mut f = File::create(&o)?;
            f.write_all(b"file contents")?;
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", ""))
        });
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(
            creator.clone(),
            &gcc,
            f.tempdir.path(),
            &[],
            &[],
            &pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        // We should now have a fake object file.
        assert!(fs::metadata(&obj).is_ok());
        // The preprocessor invocation.
        const PREPROCESSOR_STDERR: &[u8] = b"something went wrong";
        next_command(
            &creator,
            Ok(MockChild::new(
                exit_status(1),
                b"preprocessor output",
                PREPROCESSOR_STDERR,
            )),
        );
        let cwd = f.tempdir.path();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        let (cached, res) = runtime
            .block_on(async {
                hasher
                    .get_cached_or_compile(
                        &service,
                        None,
                        creator,
                        storage,
                        arguments,
                        cwd.to_path_buf(),
                        vec![],
                        CacheControl::Default,
                        pool,
                    )
                    .await
            })
            .unwrap();
        assert_eq!(cached, CompileResult::Error);
        assert_eq!(exit_status(1), res.status);
        // Shouldn't get anything on stdout, since that would just be preprocessor spew!
        assert_eq!(b"", res.stdout.as_slice());
        assert_eq!(PREPROCESSOR_STDERR, res.stderr.as_slice());
        // Errors in preprocessing should remove the object file.
        assert!(fs::metadata(&obj).is_err());
    }

    // A compile that fails on the build server has to reach the client with its exit code; it used
    // to arrive as "killed by signal 1".
    #[test]
    #[cfg(feature = "dist-client")]
    fn test_compiler_get_cached_or_compile_dist_failed_compile() {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let storage = DiskCache::new(
            f.tempdir.path().join("cache"),
            u64::MAX,
            &pool,
            PreprocessorCacheModeConfig::default(),
            CacheMode::ReadWrite,
            vec![],
        );
        let storage = Arc::new(storage);
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(
            creator.clone(),
            &gcc,
            f.tempdir.path(),
            &[],
            &[],
            &pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
        );
        const COMPILER_STDERR: &[u8] = b"foo.c:1: error: expected ';'";
        let dist_client = test_dist::OneshotClient::new(1, vec![], COMPILER_STDERR.to_owned());
        let service = server::SccacheService::mock_with_dist_client(
            dist_client.clone(),
            storage.clone(),
            pool.clone(),
        );
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let mut hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        let (cached, res) = runtime
            .block_on(async {
                hasher
                    .get_cached_or_compile(
                        &service,
                        Some(dist_client.clone()),
                        creator.clone(),
                        storage.clone(),
                        arguments.clone(),
                        f.tempdir.path().to_path_buf(),
                        vec![],
                        CacheControl::Default,
                        pool.clone(),
                    )
                    .await
            })
            .unwrap();
        match cached {
            CompileResult::CompileFailed(DistType::Ok(_), _) => {}
            _ => panic!("Unexpected compile result: {:?}", cached),
        }
        assert_eq!(res.status.code(), Some(1));
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(res.status.signal(), None);
        }
        assert!(res.stderr.ends_with(COMPILER_STDERR));
    }

    #[test_case(true ; "with preprocessor cache")]
    #[test_case(false ; "without preprocessor cache")]
    #[cfg(feature = "dist-client")]
    fn test_compiler_get_cached_or_compile_dist_error(preprocessor_cache_mode: bool) {
        drop(env_logger::try_init());
        let creator = new_creator();
        let f = TestFixture::new();
        let gcc = f.mk_bin("gcc").unwrap();
        let runtime = Runtime::new().unwrap();
        let pool = runtime.handle().clone();
        let dist_clients = vec![
            test_dist::ErrorPutToolchainClient::new(),
            test_dist::ErrorAllocJobClient::new(),
            test_dist::ErrorSubmitToolchainClient::new(),
            test_dist::ErrorRunJobClient::new(),
        ];
        // Write a dummy input file so the preprocessor cache mode can work
        std::fs::write(f.tempdir.path().join("foo.c"), "whatever").unwrap();
        let storage = DiskCache::new(
            f.tempdir.path().join("cache"),
            u64::MAX,
            &pool,
            PreprocessorCacheModeConfig {
                use_preprocessor_cache_mode: preprocessor_cache_mode,
                ..Default::default()
            },
            CacheMode::ReadWrite,
            vec![],
        );
        let storage = Arc::new(storage);
        // Pretend to be GCC.
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "compiler_id=gcc", "")),
        );
        next_assembler(&creator, "GNU assembler (GNU Binutils) 2.42", "");
        let c = get_compiler_info(
            creator.clone(),
            &gcc,
            f.tempdir.path(),
            &[],
            &[],
            &pool,
            None,
        )
        .wait()
        .unwrap()
        .0;
        const COMPILER_STDOUT: &[u8] = b"compiler stdout";
        const COMPILER_STDERR: &[u8] = b"compiler stderr";
        // The compiler should be invoked twice, since we're forcing
        // recaching.
        let obj = f.tempdir.path().join("foo.o");
        for _ in dist_clients.iter() {
            // The preprocessor invocation.
            next_command(
                &creator,
                Ok(MockChild::new(exit_status(0), "preprocessor output", "")),
            );
            // The compiler invocation.
            let o = obj.clone();
            next_command_calls(&creator, move |_| {
                // Pretend to compile something.
                let mut f = File::create(&o)?;
                f.write_all(b"file contents")?;
                Ok(MockChild::new(
                    exit_status(0),
                    COMPILER_STDOUT,
                    COMPILER_STDERR,
                ))
            });
        }
        let cwd = f.tempdir.path();
        let arguments = ovec!["-c", "foo.c", "-o", "foo.o"];
        let hasher = match c.parse_arguments(&arguments, ".".as_ref(), &[]) {
            CompilerArguments::Ok(h) => h,
            o => panic!("Bad result from parse_arguments: {:?}", o),
        };
        // All these dist clients will fail, but should still result in successful compiles
        for dist_client in dist_clients {
            let service = server::SccacheService::mock_with_dist_client(
                dist_client.clone(),
                storage.clone(),
                pool.clone(),
            );

            if obj.is_file() {
                fs::remove_file(&obj).unwrap();
            }
            let mut hasher = hasher.clone();
            let (cached, res) = hasher
                .get_cached_or_compile(
                    &service,
                    Some(dist_client.clone()),
                    creator.clone(),
                    storage.clone(),
                    arguments.clone(),
                    cwd.to_path_buf(),
                    vec![],
                    CacheControl::ForceRecache,
                    pool.clone(),
                )
                .wait()
                .expect("Does not error if storage put fails. qed");
            // Ensure that the object file was created.
            assert!(fs::metadata(&obj).map(|m| m.len() > 0).unwrap());
            match cached {
                CompileResult::CacheMiss(
                    MissType::ForcedRecache,
                    DistType::Error,
                    _,
                    DirectCacheType::NotAttempted,
                    f,
                ) => {
                    // wait on cache write future so we don't race with it!
                    f.wait().unwrap();
                }
                _ => panic!("Unexpected compile result: {:?}", cached),
            }
            assert_eq!(exit_status(0), res.status);
            assert_eq!(COMPILER_STDOUT, res.stdout.as_slice());
            assert_eq!(COMPILER_STDERR, res.stderr.as_slice());
        }
    }

    #[test]
    #[cfg(unix)]
    fn test_single_compile_command_uses_only_client_env() {
        let runtime = Runtime::new().unwrap();
        let storage = Arc::new(MockStorage::new(None, false));
        let service: server::SccacheService<ProcessCommandCreator> =
            server::SccacheService::mock_with_storage(storage, runtime.handle().clone());
        let client = crate::jobserver::Client::new_num(1);
        let creator = <ProcessCommandCreator as CommandCreator>::new(&client);
        let cmd = SingleCompileCommand {
            executable: "/usr/bin/env".into(),
            arguments: vec![],
            env_vars: vec![("SCCACHE_TEST_ONLY".into(), "1".into())],
            cwd: std::env::temp_dir(),
            share_jobserver: false,
        };
        let output = runtime.block_on(cmd.execute(&service, &creator)).unwrap();
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            "SCCACHE_TEST_ONLY=1\n"
        );
    }
}

#[cfg(test)]
#[cfg(feature = "dist-client")]
mod test_dist {
    use crate::dist::pkg;
    use crate::dist::{
        self, AllocJobResult, CompileCommand, JobAlloc, JobComplete, JobId, OutputData,
        PathTransformer, ProcessOutput, RunJobResult, SchedulerStatusResult, ServerId,
        SubmitToolchainResult, Toolchain,
    };
    use async_trait::async_trait;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, atomic::AtomicBool};

    use crate::errors::*;

    pub struct ErrorPutToolchainClient;
    impl ErrorPutToolchainClient {
        #[allow(clippy::new_ret_no_self)]
        pub fn new() -> Arc<dyn dist::Client> {
            Arc::new(ErrorPutToolchainClient)
        }
    }
    #[async_trait]
    impl dist::Client for ErrorPutToolchainClient {
        async fn do_alloc_job(&self, _: Toolchain) -> Result<AllocJobResult> {
            unreachable!()
        }
        async fn do_get_status(&self) -> Result<SchedulerStatusResult> {
            unreachable!()
        }
        async fn do_submit_toolchain(
            &self,
            _: JobAlloc,
            _: Toolchain,
        ) -> Result<SubmitToolchainResult> {
            unreachable!()
        }
        async fn do_run_job(
            &self,
            _: JobAlloc,
            _: CompileCommand,
            _: Vec<String>,
            _: Box<dyn pkg::InputsPackager>,
        ) -> Result<(RunJobResult, PathTransformer)> {
            unreachable!()
        }
        async fn put_toolchain(
            &self,
            _: PathBuf,
            _: String,
            _: Box<dyn pkg::ToolchainPackager>,
        ) -> Result<(Toolchain, Option<(String, PathBuf)>)> {
            Err(anyhow!("MOCK: put toolchain failure"))
        }
        fn rewrite_includes_only(&self) -> bool {
            false
        }
        fn get_custom_toolchain(&self, _exe: &Path) -> Option<PathBuf> {
            None
        }
    }

    pub struct ErrorAllocJobClient {
        tc: Toolchain,
    }
    impl ErrorAllocJobClient {
        #[allow(clippy::new_ret_no_self)]
        pub fn new() -> Arc<dyn dist::Client> {
            Arc::new(Self {
                tc: Toolchain {
                    archive_id: "somearchiveid".to_owned(),
                },
            })
        }
    }
    #[async_trait]
    impl dist::Client for ErrorAllocJobClient {
        async fn do_alloc_job(&self, tc: Toolchain) -> Result<AllocJobResult> {
            assert_eq!(self.tc, tc);
            Err(anyhow!("MOCK: alloc job failure"))
        }
        async fn do_get_status(&self) -> Result<SchedulerStatusResult> {
            unreachable!()
        }
        async fn do_submit_toolchain(
            &self,
            _: JobAlloc,
            _: Toolchain,
        ) -> Result<SubmitToolchainResult> {
            unreachable!()
        }
        async fn do_run_job(
            &self,
            _: JobAlloc,
            _: CompileCommand,
            _: Vec<String>,
            _: Box<dyn pkg::InputsPackager>,
        ) -> Result<(RunJobResult, PathTransformer)> {
            unreachable!()
        }
        async fn put_toolchain(
            &self,
            _: PathBuf,
            _: String,
            _: Box<dyn pkg::ToolchainPackager>,
        ) -> Result<(Toolchain, Option<(String, PathBuf)>)> {
            Ok((self.tc.clone(), None))
        }
        fn rewrite_includes_only(&self) -> bool {
            false
        }
        fn get_custom_toolchain(&self, _exe: &Path) -> Option<PathBuf> {
            None
        }
    }

    pub struct ErrorSubmitToolchainClient {
        has_started: AtomicBool,
        tc: Toolchain,
    }
    impl ErrorSubmitToolchainClient {
        #[allow(clippy::new_ret_no_self)]
        pub fn new() -> Arc<dyn dist::Client> {
            Arc::new(Self {
                has_started: AtomicBool::default(),
                tc: Toolchain {
                    archive_id: "somearchiveid".to_owned(),
                },
            })
        }
    }

    #[async_trait]
    impl dist::Client for ErrorSubmitToolchainClient {
        async fn do_alloc_job(&self, tc: Toolchain) -> Result<AllocJobResult> {
            assert!(
                !self
                    .has_started
                    .swap(true, std::sync::atomic::Ordering::AcqRel)
            );
            assert_eq!(self.tc, tc);
            Ok(AllocJobResult::Success {
                job_alloc: JobAlloc {
                    auth: "abcd".to_owned(),
                    job_id: JobId(0),
                    server_id: ServerId::new(([0, 0, 0, 0], 1).into()),
                },
                need_toolchain: true,
            })
        }
        async fn do_get_status(&self) -> Result<SchedulerStatusResult> {
            unreachable!("fn do_get_status is not used for this test. qed")
        }
        async fn do_submit_toolchain(
            &self,
            job_alloc: JobAlloc,
            tc: Toolchain,
        ) -> Result<SubmitToolchainResult> {
            assert_eq!(job_alloc.job_id, JobId(0));
            assert_eq!(self.tc, tc);
            Err(anyhow!("MOCK: submit toolchain failure"))
        }
        async fn do_run_job(
            &self,
            _: JobAlloc,
            _: CompileCommand,
            _: Vec<String>,
            _: Box<dyn pkg::InputsPackager>,
        ) -> Result<(RunJobResult, PathTransformer)> {
            unreachable!("fn do_run_job is not used for this test. qed")
        }
        async fn put_toolchain(
            &self,
            _: PathBuf,
            _: String,
            _: Box<dyn pkg::ToolchainPackager>,
        ) -> Result<(Toolchain, Option<(String, PathBuf)>)> {
            Ok((self.tc.clone(), None))
        }
        fn rewrite_includes_only(&self) -> bool {
            false
        }
        fn get_custom_toolchain(&self, _exe: &Path) -> Option<PathBuf> {
            None
        }
    }

    pub struct ErrorRunJobClient {
        has_started: AtomicBool,
        tc: Toolchain,
    }
    impl ErrorRunJobClient {
        #[allow(clippy::new_ret_no_self)]
        pub fn new() -> Arc<dyn dist::Client> {
            Arc::new(Self {
                has_started: AtomicBool::default(),
                tc: Toolchain {
                    archive_id: "somearchiveid".to_owned(),
                },
            })
        }
    }

    #[async_trait]
    impl dist::Client for ErrorRunJobClient {
        async fn do_alloc_job(&self, tc: Toolchain) -> Result<AllocJobResult> {
            assert!(
                !self
                    .has_started
                    .swap(true, std::sync::atomic::Ordering::AcqRel)
            );
            assert_eq!(self.tc, tc);
            Ok(AllocJobResult::Success {
                job_alloc: JobAlloc {
                    auth: "abcd".to_owned(),
                    job_id: JobId(0),
                    server_id: ServerId::new(([0, 0, 0, 0], 1).into()),
                },
                need_toolchain: true,
            })
        }
        async fn do_get_status(&self) -> Result<SchedulerStatusResult> {
            unreachable!()
        }
        async fn do_submit_toolchain(
            &self,
            job_alloc: JobAlloc,
            tc: Toolchain,
        ) -> Result<SubmitToolchainResult> {
            assert_eq!(job_alloc.job_id, JobId(0));
            assert_eq!(self.tc, tc);
            Ok(SubmitToolchainResult::Success)
        }
        async fn do_run_job(
            &self,
            job_alloc: JobAlloc,
            command: CompileCommand,
            _: Vec<String>,
            _: Box<dyn pkg::InputsPackager>,
        ) -> Result<(RunJobResult, PathTransformer)> {
            assert_eq!(job_alloc.job_id, JobId(0));
            assert_eq!(command.executable, "/overridden/compiler");
            Err(anyhow!("MOCK: run job failure"))
        }
        async fn put_toolchain(
            &self,
            _: PathBuf,
            _: String,
            _: Box<dyn pkg::ToolchainPackager>,
        ) -> Result<(Toolchain, Option<(String, PathBuf)>)> {
            Ok((
                self.tc.clone(),
                Some((
                    "/overridden/compiler".to_owned(),
                    PathBuf::from("somearchiveid"),
                )),
            ))
        }
        fn rewrite_includes_only(&self) -> bool {
            false
        }
        fn get_custom_toolchain(&self, _exe: &Path) -> Option<PathBuf> {
            None
        }
    }

    pub struct OneshotClient {
        has_started: AtomicBool,
        tc: Toolchain,
        output: ProcessOutput,
    }

    impl OneshotClient {
        #[allow(clippy::new_ret_no_self)]
        pub fn new(code: i32, stdout: Vec<u8>, stderr: Vec<u8>) -> Arc<dyn dist::Client> {
            Arc::new(Self {
                has_started: AtomicBool::default(),
                tc: Toolchain {
                    archive_id: "somearchiveid".to_owned(),
                },
                output: ProcessOutput::fake_output(code, stdout, stderr),
            })
        }
    }

    #[async_trait]
    impl dist::Client for OneshotClient {
        async fn do_alloc_job(&self, tc: Toolchain) -> Result<AllocJobResult> {
            assert!(
                !self
                    .has_started
                    .swap(true, std::sync::atomic::Ordering::AcqRel)
            );
            assert_eq!(self.tc, tc);

            Ok(AllocJobResult::Success {
                job_alloc: JobAlloc {
                    auth: "abcd".to_owned(),
                    job_id: JobId(0),
                    server_id: ServerId::new(([0, 0, 0, 0], 1).into()),
                },
                need_toolchain: true,
            })
        }
        async fn do_get_status(&self) -> Result<SchedulerStatusResult> {
            unreachable!("fn do_get_status is not used for this test. qed")
        }
        async fn do_submit_toolchain(
            &self,
            job_alloc: JobAlloc,
            tc: Toolchain,
        ) -> Result<SubmitToolchainResult> {
            assert_eq!(job_alloc.job_id, JobId(0));
            assert_eq!(self.tc, tc);

            Ok(SubmitToolchainResult::Success)
        }
        async fn do_run_job(
            &self,
            job_alloc: JobAlloc,
            command: CompileCommand,
            outputs: Vec<String>,
            inputs_packager: Box<dyn pkg::InputsPackager>,
        ) -> Result<(RunJobResult, PathTransformer)> {
            assert_eq!(job_alloc.job_id, JobId(0));
            assert_eq!(command.executable, "/overridden/compiler");

            let mut inputs = vec![];
            let path_transformer = inputs_packager.write_inputs(&mut inputs).unwrap();
            let outputs = outputs
                .into_iter()
                .map(|name| {
                    let data = format!("some data in {}", name);
                    let data = OutputData::try_from_reader(data.as_bytes()).unwrap();
                    (name, data)
                })
                .collect();
            let result = RunJobResult::Complete(JobComplete {
                output: self.output.clone(),
                outputs,
            });
            Ok((result, path_transformer))
        }
        async fn put_toolchain(
            &self,
            _: PathBuf,
            _: String,
            _: Box<dyn pkg::ToolchainPackager>,
        ) -> Result<(Toolchain, Option<(String, PathBuf)>)> {
            Ok((
                self.tc.clone(),
                Some((
                    "/overridden/compiler".to_owned(),
                    PathBuf::from("somearchiveid"),
                )),
            ))
        }
        fn rewrite_includes_only(&self) -> bool {
            false
        }
        fn get_custom_toolchain(&self, _exe: &Path) -> Option<PathBuf> {
            None
        }
    }
}
