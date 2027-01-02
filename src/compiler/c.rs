// Copyright 2016 Mozilla Foundation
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

use crate::cache::{DirectOutcome, FileObjectSource, Storage};
use crate::compiler::preprocessor_cache::{
    DirectInputs, FileClock, FileDigests, RecordedInclude, SystemFileClock, compilation_tree_root,
    digest_and_scan, in_key_env, preprocessor_cache_entry_hash_key, read_regular_file,
};
use crate::compiler::search_list::{
    self, Directives, Entered, Markers, SearchList, SearchListKey, Shadows, TakenLine,
    include_args, probe_builtin_folders, user_folders,
};
use crate::compiler::{
    Cacheable, ColorMode, Compilation, CompileCommand, Compiler, CompilerArguments, CompilerHasher,
    CompilerKind, HashResult, Language,
};
#[cfg(feature = "dist-client")]
use crate::compiler::{DistPackagers, NoopOutputsRewriter};
use crate::config::{PreprocessorCacheModeConfig, compile_basedirs};
use crate::dist;
#[cfg(feature = "dist-client")]
use crate::dist::pkg;
use crate::mock_command::CommandCreatorSync;
use crate::util::{
    Digest, HashToDigest, MetadataCtimeExt, Timestamp, decode_path, encode_path, hash_all,
    strip_basedirs, strip_basedirs_from_arg,
};
use crate::{compiler::DirectCacheType, errors::*};
use async_trait::async_trait;
use fs_err as fs;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::hash::Hash;
use std::io;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;

use super::CacheControl;
use super::direct_rules::{self, Decision};
use super::path_defines::{self, DefinesInKey};
use super::preprocessor_cache::PreprocessorCacheEntry;

/// A generic implementation of the `Compiler` trait for C/C++ compilers.
#[derive(Clone)]
pub struct CCompiler<I>
where
    I: CCompilerImpl,
{
    executable: PathBuf,
    executable_digest: String,
    compiler: I,
}

/// A generic implementation of the `CompilerHasher` trait for C/C++ compilers.
#[derive(Debug, Clone)]
pub struct CCompilerHasher<I>
where
    I: CCompilerImpl,
{
    parsed_args: ParsedArguments,
    executable: PathBuf,
    executable_digest: String,
    compiler: I,
}

/// Artifact produced by a C/C++ compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactDescriptor {
    /// Path to the artifact.
    pub path: PathBuf,
    /// Whether the artifact is an optional object file.
    pub optional: bool,
}

/// The results of parsing a compiler commandline.
#[allow(dead_code)]
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct ParsedArguments {
    /// The input source file.
    pub input: PathBuf,
    /// Whether to prepend the input with `--`
    pub double_dash_input: bool,
    /// The type of language used in the input source file.
    pub language: Language,
    /// The flag required to compile for the given language
    pub compilation_flag: OsString,
    /// The file in which to generate dependencies.
    pub depfile: Option<PathBuf>,
    /// Output files and whether it's optional, keyed by a simple name, like "obj".
    pub outputs: HashMap<&'static str, ArtifactDescriptor>,
    /// Commandline arguments for dependency generation.
    pub dependency_args: Vec<OsString>,
    /// Commandline arguments for the preprocessor (not including common_args).
    pub preprocessor_args: Vec<OsString>,
    /// Commandline arguments for the preprocessor or the compiler.
    pub common_args: Vec<OsString>,
    /// Commandline arguments for the compiler that specify the architecture given
    pub arch_args: Vec<OsString>,
    /// Commandline arguments for the preprocessor or the compiler that don't affect the computed hash.
    pub unhashed_args: Vec<OsString>,
    /// Extra unhashed files that need to be sent along with dist compiles.
    pub extra_dist_files: Vec<PathBuf>,
    /// Extra files that need to have their contents hashed.
    pub extra_hash_files: Vec<PathBuf>,
    /// Whether the compiler runs a separate assembler to produce the object file.
    pub uses_external_assembler: bool,
    /// Whether or not the `-showIncludes` argument is passed on MSVC
    pub msvc_show_includes: bool,
    /// Whether the MSVC input was given with `/Tc` or `/Tp`
    pub msvc_explicit_language: bool,
    /// Whether the compilation is generating profiling or coverage data.
    pub profile_generate: bool,
    /// The color mode.
    pub color_mode: ColorMode,
    /// arguments are incompatible with rewrite_includes_only
    pub suppress_rewrite_includes_only: bool,
    /// The first argument that keeps this compile from preprocessor cache mode (direct mode):
    /// one that is not on the allow list of `direct_rules`. Only the GCC and Clang parser sets
    /// it; the other compilers do not use direct mode at all.
    pub too_hard_for_preprocessor_cache_mode: Option<OsString>,
}

impl ParsedArguments {
    pub fn output_pretty(&self) -> Cow<'_, str> {
        self.outputs
            .get("obj")
            .and_then(|o| o.path.file_name())
            .map(|s| s.to_string_lossy())
            .unwrap_or(Cow::Borrowed("Unknown filename"))
    }

    /// The distinct architectures given with `-arch`, in command line order.
    pub fn archs(&self) -> Vec<&OsString> {
        use itertools::Itertools as _;
        self.arch_values().unique().collect()
    }

    pub fn is_multiarch(&self) -> bool {
        let mut archs = self.arch_values();
        archs
            .next()
            .is_some_and(|first| archs.any(|arch| arch != first))
    }

    fn arch_values(&self) -> impl Iterator<Item = &OsString> {
        self.arch_args
            .iter()
            .filter(|arg| *arg != super::gcc::ARCH_FLAG)
    }
}

/// A generic implementation of the `Compilation` trait for C/C++ compilers.
struct CCompilation<I: CCompilerImpl> {
    parsed_args: ParsedArguments,
    is_locally_preprocessed: bool,
    preprocessor_stderr: Vec<u8>,
    #[cfg(feature = "dist-client")]
    preprocessed_input: Vec<u8>,
    executable: PathBuf,
    compiler: I,
    cwd: PathBuf,
    env_vars: Vec<(OsString, OsString)>,
    tree_root: Option<PathBuf>,
    /// The inputs that the direct key and the preprocessor read, to check after the compile.
    direct_inputs: Option<DirectInputs>,
}

/// Supported C compilers.
#[derive(Debug, PartialEq, Eq, Clone)]
pub enum CCompilerKind {
    /// GCC
    Gcc,
    /// clang
    Clang,
    /// Diab
    Diab,
    /// Microsoft Visual C++
    Msvc,
    /// NVIDIA CUDA compiler
    Nvcc,
    /// NVIDIA CUDA front-end
    CudaFE,
    /// NVIDIA CUDA optimizer and PTX generator
    Cicc,
    /// NVIDIA CUDA PTX assembler
    Ptxas,
    /// NVIDIA hpc c, c++ compiler
    Nvhpc,
    /// Tasking VX
    TaskingVX,
}

/// An interface to a specific C compiler.
#[async_trait]
pub trait CCompilerImpl: Clone + fmt::Debug + Send + Sync + 'static {
    /// Return the kind of compiler.
    fn kind(&self) -> CCompilerKind;
    /// Return true iff this is g++ or clang++.
    fn plusplus(&self) -> bool;
    /// Return the compiler version reported by the compiler executable.
    fn version(&self) -> Option<String>;
    /// Return the identity of the assembler the compiler would run, when it
    /// runs one at all.
    fn assembler_digest(&self) -> Option<String> {
        None
    }
    /// Adjust the stdout replayed from a cache hit.
    fn cached_stdout(
        &self,
        _parsed_args: &ParsedArguments,
        stdout: Vec<u8>,
        _preprocessor_stderr: &[u8],
    ) -> Vec<u8> {
        stdout
    }
    /// Determine whether `arguments` are supported by this compiler.
    fn parse_arguments(
        &self,
        arguments: &[OsString],
        cwd: &Path,
        env_vars: &[(OsString, OsString)],
    ) -> CompilerArguments<ParsedArguments>;
    /// Run the C preprocessor with the specified set of arguments.
    #[allow(clippy::too_many_arguments)]
    async fn preprocess<T>(
        &self,
        creator: &T,
        executable: &Path,
        parsed_args: &ParsedArguments,
        cwd: &Path,
        env_vars: &[(OsString, OsString)],
        may_dist: bool,
        rewrite_includes_only: bool,
        preprocessor_cache_mode: bool,
    ) -> Result<process::Output>
    where
        T: CommandCreatorSync;
    /// Generate a command that can be used to invoke the C compiler to perform
    /// the compilation.
    fn generate_compile_commands<T>(
        &self,
        path_transformer: &mut dist::PathTransformer,
        executable: &Path,
        parsed_args: &ParsedArguments,
        cwd: &Path,
        env_vars: &[(OsString, OsString)],
        rewrite_includes_only: bool,
    ) -> Result<(
        Box<dyn CompileCommand<T>>,
        Option<dist::CompileCommand>,
        Cacheable,
    )>
    where
        T: CommandCreatorSync;
}

impl<I> CCompiler<I>
where
    I: CCompilerImpl,
{
    pub async fn new(
        compiler: I,
        executable: PathBuf,
        pool: &tokio::runtime::Handle,
    ) -> Result<CCompiler<I>> {
        let digest = Digest::file(executable.clone(), pool).await?;

        Ok(CCompiler {
            executable,
            executable_digest: {
                if let Some(version) = compiler.version() {
                    let mut m = Digest::new();
                    m.update(digest.as_bytes());
                    m.update(version.as_bytes());
                    m.finish()
                } else {
                    digest
                }
            },
            compiler,
        })
    }

    fn extract_rocm_arg(args: &ParsedArguments, flag: &str) -> Option<PathBuf> {
        args.common_args.iter().find_map(|arg| match arg.to_str() {
            Some(sarg) if sarg.starts_with(flag) => {
                Some(PathBuf::from(sarg[arg.len()..].to_string()))
            }
            _ => None,
        })
    }

    fn extract_rocm_env(env_vars: &[(OsString, OsString)], name: &str) -> Option<PathBuf> {
        env_vars.iter().find_map(|(k, v)| match v.to_str() {
            Some(path) if k == name => Some(PathBuf::from(path.to_string())),
            _ => None,
        })
    }

    // See https://clang.llvm.org/docs/HIPSupport.html for details regarding the
    // order in which the environment variables and command-line arguments control the
    // directory to search for bitcode libraries.
    fn search_hip_device_libs(
        args: &ParsedArguments,
        env_vars: &[(OsString, OsString)],
    ) -> Vec<PathBuf> {
        let rocm_path_arg: Option<PathBuf> = Self::extract_rocm_arg(args, "--rocm-path=");
        let hip_device_lib_path_arg: Option<PathBuf> =
            Self::extract_rocm_arg(args, "--hip-device-lib-path=");
        let rocm_path_env: Option<PathBuf> = Self::extract_rocm_env(env_vars, "ROCM_PATH");
        let hip_device_lib_path_env: Option<PathBuf> =
            Self::extract_rocm_env(env_vars, "HIP_DEVICE_LIB_PATH");

        let hip_device_lib_path: PathBuf = hip_device_lib_path_arg
            .or(hip_device_lib_path_env)
            .or(rocm_path_arg.map(|path| path.join("amdgcn").join("bitcode")))
            .or(rocm_path_env.map(|path| path.join("amdgcn").join("bitcode")))
            // This is the default location in official AMD packages and containers.
            .unwrap_or(PathBuf::from("/opt/rocm/amdgcn/bitcode"));

        hip_device_lib_path
            .read_dir()
            .ok()
            .map(|f| {
                let mut device_libs = f
                    .flatten()
                    .filter(|f| f.path().extension().is_some_and(|ext| ext == "bc"))
                    .map(|f| f.path())
                    .collect::<Vec<_>>();
                device_libs.sort_unstable();
                device_libs
            })
            .unwrap_or_default()
    }
}

impl<T: CommandCreatorSync, I: CCompilerImpl> Compiler<T> for CCompiler<I> {
    fn kind(&self) -> CompilerKind {
        CompilerKind::C(self.compiler.kind())
    }
    #[cfg(feature = "dist-client")]
    fn get_toolchain_packager(&self) -> Box<dyn pkg::ToolchainPackager> {
        Box::new(CToolchainPackager {
            executable: self.executable.clone(),
            kind: self.compiler.kind(),
        })
    }
    fn parse_arguments(
        &self,
        arguments: &[OsString],
        cwd: &Path,
        env_vars: &[(OsString, OsString)],
    ) -> CompilerArguments<Box<dyn CompilerHasher<T> + 'static>> {
        match self.compiler.parse_arguments(arguments, cwd, env_vars) {
            CompilerArguments::Ok(mut args) => {
                // Handle SCCACHE_EXTRAFILES
                for (k, v) in env_vars.iter() {
                    if k.as_os_str() == OsStr::new("SCCACHE_EXTRAFILES") {
                        args.extra_hash_files.extend(std::env::split_paths(&v));
                    }
                }

                // Handle cache invalidation for the ROCm device bitcode libraries. Every HIP
                // object links in some LLVM bitcode libraries (.bc files), so in some sense
                // every HIP object compilation has an direct dependency on those bitcode
                // libraries.
                //
                // The bitcode libraries are unlikely to change **except** when a ROCm version
                // changes, so for correctness we should take these bitcode libraries into
                // account by adding them to `extra_hash_files`.
                //
                // In reality, not every available bitcode library is needed, but that is
                // too much to handle on our side so we just hash every bitcode library we find.
                if args.language == Language::Hip {
                    args.extra_hash_files
                        .extend(Self::search_hip_device_libs(&args, env_vars));
                }

                CompilerArguments::Ok(Box::new(CCompilerHasher {
                    parsed_args: args,
                    executable: self.executable.clone(),
                    executable_digest: self.executable_digest.clone(),
                    compiler: self.compiler.clone(),
                }))
            }
            CompilerArguments::CannotCache(why, extra_info) => {
                CompilerArguments::CannotCache(why, extra_info)
            }
            CompilerArguments::NotCompilation => CompilerArguments::NotCompilation,
        }
    }

    fn box_clone(&self) -> Box<dyn Compiler<T>> {
        Box::new((*self).clone())
    }
}

#[async_trait]
impl<T, I> CompilerHasher<T> for CCompilerHasher<I>
where
    T: CommandCreatorSync,
    I: CCompilerImpl,
{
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
    ) -> Result<HashResult<T>> {
        // The clock of the digest memo, so that a test can move it; the wall clock without one.
        let file_digests = storage.file_digests();
        let start_of_compilation = file_digests
            .map(FileDigests::now)
            .unwrap_or_else(|| SystemFileClock.now());

        let mut extra_hashes = hash_all(&self.parsed_args.extra_hash_files, &pool.clone()).await?;
        // Hashed before the preprocessor too, so checked again with the source (CR-01).
        let extra_files: Vec<PathBuf> = (self.parsed_args.extra_hash_files.iter())
            .map(|path| cwd.join(path))
            .collect();
        // The assembler that turns the compiler's output into the object file is
        // as much a part of the result as the compiler itself.
        let assembler_digest = if self.parsed_args.uses_external_assembler {
            self.compiler.assembler_digest()
        } else {
            None
        };
        // Create an argument vector containing both preprocessor and arch args, to
        // use in creating a hash key
        let mut preprocessor_and_arch_args = self.parsed_args.preprocessor_args.clone();
        preprocessor_and_arch_args.extend(self.parsed_args.arch_args.clone());
        // common_args is used in preprocessing too
        preprocessor_and_arch_args.extend(self.parsed_args.common_args.clone());

        let absolute_input_path: Cow<'_, _> = if self.parsed_args.input.is_absolute() {
            Cow::Borrowed(&self.parsed_args.input)
        } else {
            Cow::Owned(cwd.join(&self.parsed_args.input))
        };

        // Try to look for a cached preprocessing step for this compilation
        // request.
        let preprocessor_cache_mode_config = storage.preprocessor_cache_mode_config();
        let basedirs = compile_basedirs(&env_vars, storage.basedirs());

        let needs_preprocessing = self.parsed_args.language.needs_c_preprocessing();
        if !needs_preprocessing {
            debug!(
                "generate_hash_key: Disabling preprocessor cache because {} language doesn't need C preprocessing",
                self.parsed_args.language.as_str()
            );
        }

        // Direct mode is on for this compile. Such a compile records one lookup outcome, and
        // `decision` says whether it may read and write an entry: once a rule refuses it, it
        // does neither (see `direct_rules`).
        let direct_on =
            needs_preprocessing && preprocessor_cache_mode_config.use_preprocessor_cache_mode;
        let mut decision = Decision::allowed();
        if direct_on {
            let direct_env = env_vars
                .iter()
                .find(|(key, _)| key == "SCCACHE_DIRECT")
                .and_then(|(_, val)| val.to_str());
            if direct_env
                .is_some_and(|val| matches!(val.to_lowercase().as_str(), "false" | "off" | "0"))
            {
                debug!(
                    "generate_hash_key: Disabling preprocessor cache because SCCACHE_DIRECT=false"
                );
                decision.refuse(direct_rules::OFF);
            }
            if let Some((name, _)) = (env_vars.iter()).find(|(key, _)| {
                direct_rules::DEPENDENCY_ENV_VARS
                    .iter()
                    .any(|var| key == var)
            }) {
                debug!(
                    "[{}]: no preprocessor cache: {name:?} makes the preprocessor write a \
                     dependency file",
                    self.parsed_args.output_pretty()
                );
                decision.refuse(direct_rules::DEPENDENCY_ENV);
            }
            if let Some(arg) = &self.parsed_args.too_hard_for_preprocessor_cache_mode {
                debug!(
                    "generate_hash_key: Cannot use preprocessor cache because of {:?}",
                    arg
                );
                decision.refuse(direct_rules::FLAG);
            }
            // The allow list is of GCC and Clang flags, and header and module builds are not
            // modelled.
            let kind = self.compiler.kind();
            let modelled = matches!(
                self.parsed_args.language,
                Language::C
                    | Language::Cxx
                    | Language::ObjectiveC
                    | Language::ObjectiveCxx
                    | Language::AssemblerToPreprocess
            );
            if !matches!(kind, CCompilerKind::Gcc | CCompilerKind::Clang) || !modelled {
                debug!(
                    "generate_hash_key: Cannot use preprocessor cache for {:?} with {kind:?}",
                    self.parsed_args.language
                );
                decision.refuse(direct_rules::FLAG);
            }
            let args = &self.parsed_args;
            let all_args = (args.common_args.iter())
                .chain(&args.preprocessor_args)
                .chain(&args.arch_args)
                .chain(&args.dependency_args)
                .chain(&args.unhashed_args);
            if direct_rules::holds_time_macro(all_args.clone().map(OsString::as_os_str)) {
                debug!(
                    "generate_hash_key: Cannot use preprocessor cache: a time macro in an argument"
                );
                decision.refuse(direct_rules::TIME_MACRO);
            }
            if let Some(rule) = direct_rules::probe_in_arguments(all_args.map(OsString::as_os_str))
            {
                debug!(
                    "generate_hash_key: Cannot use preprocessor cache: __has_include or __has_embed in an argument"
                );
                decision.refuse(rule);
            }
            if direct_rules::has_implicit_pch(&args.preprocessor_args, &cwd) {
                debug!(
                    "generate_hash_key: Cannot use preprocessor cache: a PCH next to an -include"
                );
                decision.refuse(direct_rules::PCH);
            }
        }

        // Rule K: when the flags put the -D values into the key as written, the direct-mode key
        // (which strips the basedirs from them) would lead another folder to this folder's
        // object. So no direct-mode lookup and no entry for such a compile.
        let defines_as_written = path_defines::as_written_before_text(
            &self.parsed_args,
            self.compiler.kind(),
            rewrite_includes_only,
            &cwd,
            &basedirs,
        );
        if direct_on && let Some(reason) = defines_as_written {
            debug!(
                "[{}]: no preprocessor cache: the -D values go into the key as written: {reason}",
                self.parsed_args.output_pretty()
            );
            decision.refuse(direct_rules::PATH_DEFINE);
        }
        // The digest of the source that the direct key hashed: the compile checks it again.
        let mut source_digest = None;
        // A key that cannot be made is a fault of direct mode: a miss, not a failed compile
        // (D-11, review IN-02).
        let mut key_fault = false;
        let mut preprocessor_key = if direct_on && decision.is_allowed() {
            let key = preprocessor_cache_entry_hash_key(
                &self.executable_digest,
                self.parsed_args.language,
                &preprocessor_and_arch_args,
                &extra_hashes,
                assembler_digest.as_deref(),
                &env_vars,
                &absolute_input_path,
                &cwd,
                &self.parsed_args.dependency_args,
                self.compiler.plusplus(),
                self.parsed_args.is_multiarch(),
                preprocessor_cache_mode_config,
                &basedirs,
                file_digests,
            );
            // The text of the source refuses direct mode.
            match key {
                Ok(Ok(key)) => {
                    source_digest = Some(key.source_digest);
                    Some(key.key)
                }
                Ok(Err(rule)) => {
                    decision.refuse(rule);
                    None
                }
                Err(e) => {
                    debug!(
                        "[{}]: no direct key, so a miss: {e:#}",
                        self.parsed_args.output_pretty()
                    );
                    key_fault = true;
                    None
                }
            }
        } else {
            None
        };
        if direct_on && let Some(rule) = decision.rule() {
            storage.record_direct(DirectOutcome::NotAllowed(rule));
        } else if key_fault {
            storage.record_direct(DirectOutcome::Fault);
        }
        // Only a compile that may use direct mode keeps the line markers in its preprocessed
        // text; a refused one, and one with no key, preprocesses as with direct mode off, so it
        // has the same key.
        let use_preprocessor_cache_mode = direct_on && decision.is_allowed() && !key_fault;

        let direct_attempted = preprocessor_key.is_some() && cache_control == CacheControl::Default;

        // The checkout this compilation belongs to. Basedirs make every checkout
        // listed share one cache entry, so the include files a preprocessor
        // cache entry records have to be checked against this tree's copies and
        // not against the ones that happened to write the entry, and the
        // dependency file has to name this tree's files.
        let tree_root = compilation_tree_root(&absolute_input_path, &cwd, &basedirs)?;

        // Verify mode (D-02): a found entry, which the key of the preprocessor output checks.
        let mut verify_against: Option<VerifyAgainst> = None;
        // The files that the compiler entered, and the includes of each, for the shadow check.
        let mut entered = Vec::new();
        let mut directives = Vec::new();
        let mut unechoed = false;
        // The lines of `-dI` that left the text: they go into the key with the basedirs of the
        // key (see `taken_digest`).
        let mut taken = Vec::new();
        let (preprocessor_output, preprocessor_stderr, include_files) = if needs_preprocessing {
            if let Some(preprocessor_key) = &preprocessor_key
                && cache_control == CacheControl::Default
            {
                // A storage that cannot give the entry (a disk or network fault) gives a miss,
                // not a failed compilation: the compile goes on to the preprocessor.
                let outcome = match storage.get_preprocessor_cache_entry(preprocessor_key).await {
                    Err(e) => {
                        debug!("Direct-mode entry fault, so a miss: {preprocessor_key}: {e:#}");
                        Some(DirectOutcome::Fault)
                    }
                    Ok(None) => Some(DirectOutcome::NoEntry),
                    Ok(Some(mut seekable)) => {
                        match read_preprocessor_cache_entry(&mut seekable, preprocessor_key) {
                            None => Some(DirectOutcome::NoEntry),
                            Some(preprocessor_cache_entry) => {
                                // The lookup stats and reads the files of the entry: blocking
                                // work, off the runtime (review WR-07). A join error is a miss.
                                let (lookup_storage, lookup_root, lookup_cwd) =
                                    (storage.clone(), tree_root.clone(), cwd.clone());
                                let looked_up = pool
                                    .spawn_blocking(move || {
                                        let found = preprocessor_cache_entry.lookup_result_digest(
                                            preprocessor_cache_mode_config,
                                            lookup_root.as_deref(),
                                            &lookup_cwd,
                                            lookup_storage.file_digests(),
                                        );
                                        (preprocessor_cache_entry, found)
                                    })
                                    .await;
                                let (preprocessor_cache_entry, found) = match looked_up {
                                    Ok(looked_up) => looked_up,
                                    Err(e) => {
                                        debug!("The direct lookup ended with no answer: {e}");
                                        (PreprocessorCacheEntry::new(), None)
                                    }
                                };
                                match found {
                                    // The outcome is known once the preprocessor ran.
                                    Some(key) if preprocessor_cache_mode_config.verify => {
                                        debug!(
                                            "Preprocessor cache hit to verify: {preprocessor_key}"
                                        );
                                        verify_against = Some(VerifyAgainst {
                                            direct_key: preprocessor_key.clone(),
                                            result_key: key,
                                            entry: preprocessor_cache_entry,
                                        });
                                        None
                                    }
                                    Some(key) => {
                                        debug!("Preprocessor cache hit: {preprocessor_key}");
                                        storage.record_direct(DirectOutcome::Hit);
                                        // A compile of the hit (its result is gone) reads
                                        // these files.
                                        let mut files = extra_files.clone();
                                        files.extend(
                                            preprocessor_cache_entry
                                                .include_paths(&key, tree_root.as_deref()),
                                        );
                                        let direct_inputs = source_digest.clone().map(|digest| {
                                            DirectInputs::new(
                                                absolute_input_path.to_path_buf(),
                                                digest,
                                                files,
                                                start_of_compilation,
                                            )
                                        });
                                        // A compiler binary may be a symlink to another and
                                        // so has the same digest, but that means
                                        // the toolchain will not contain the correct path
                                        // to invoke the compiler! Add the compiler
                                        // executable path to try and prevent this
                                        let weak_toolchain_key = format!(
                                            "{}-{}",
                                            self.executable.to_string_lossy(),
                                            self.executable_digest
                                        );
                                        return Ok(HashResult {
                                            key,
                                            compilation: Box::new(CCompilation {
                                                parsed_args: self.parsed_args.clone(),
                                                is_locally_preprocessed: false,
                                                preprocessor_stderr: Vec::new(),
                                                #[cfg(feature = "dist-client")]
                                                preprocessed_input:
                                                    PREPROCESSING_SKIPPED_COMPILE_POISON.to_vec(),
                                                executable: self.executable.clone(),
                                                compiler: self.compiler.to_owned(),
                                                cwd: cwd.clone(),
                                                env_vars: env_vars.clone(),
                                                tree_root: tree_root.clone(),
                                                direct_inputs,
                                            }),
                                            weak_toolchain_key,
                                            direct_cache_type: DirectCacheType::Hit,
                                        });
                                    }
                                    None => {
                                        debug!("Preprocessor cache miss: {preprocessor_key}");
                                        Some(DirectOutcome::Changed)
                                    }
                                }
                            }
                        }
                    }
                };
                if let Some(outcome) = outcome {
                    storage.record_direct(outcome);
                }
            }

            let result = self
                .compiler
                .preprocess(
                    creator,
                    &self.executable,
                    &self.parsed_args,
                    &cwd,
                    &env_vars,
                    may_dist,
                    rewrite_includes_only,
                    use_preprocessor_cache_mode,
                )
                .await;
            let out_pretty = self.parsed_args.output_pretty().into_owned();
            // Verify mode: a preprocessor that fails for a found entry gives no key to compare,
            // so the check failed (review WR-01). A non-zero exit can be a gap of the model (the
            // entry would give an object for a compile that fails), so that entry is removed. A
            // signal (a killed compiler) or a run that did not start says nothing about the
            // entry, so it stays.
            if let Err(e) = &result
                && let Some(verify) = verify_against.take()
            {
                let source = absolute_input_path.display();
                match e.downcast_ref::<ProcessError>() {
                    Some(ProcessError(output)) if output.status.code().is_some() => {
                        warn!(
                            "Direct mode verify: {source}: the entry gives the result {}, but \
                             the preprocessor fails ({}); the entry is removed",
                            verify.result_key, output.status,
                        );
                        storage.remove_preprocessor_cache_entry(&verify.direct_key);
                    }
                    Some(ProcessError(output)) => warn!(
                        "Direct mode verify: {source}: the preprocessor stopped ({}); the entry \
                         stays",
                        output.status,
                    ),
                    None => warn!(
                        "Direct mode verify: {source}: the preprocessor did not run ({e:#}); the \
                         entry stays"
                    ),
                }
                storage.record_direct(DirectOutcome::VerifyFailed);
            }
            let result = result.map_err(|e| {
                debug!("[{}]: preprocessor failed: {:?}", out_pretty, e);
                e
            });

            let outputs = self.parsed_args.outputs.clone();
            let args_cwd = cwd.clone();

            let mut preprocessor_result = result.or_else(move |err| {
                // Errors remove all traces of potential output.
                debug!("removing files {:?}", outputs);

                let v: std::result::Result<(), std::io::Error> =
                    outputs.values().try_for_each(|output| {
                        let mut path = args_cwd.clone();
                        path.push(&output.path);
                        match fs::metadata(&path) {
                            // File exists, remove it.
                            Ok(_) => fs::remove_file(&path),
                            _ => Ok(()),
                        }
                    });
                if v.is_err() {
                    warn!("Could not remove files after preprocessing failed!");
                }

                match err.downcast::<ProcessError>() {
                    Ok(ProcessError(output)) => {
                        debug!(
                            "[{}]: preprocessor returned error status {:?}",
                            out_pretty,
                            output.status.code()
                        );
                        // Drop the stdout since it's the preprocessor output,
                        // just hand back stderr and the exit status.
                        bail!(ProcessError(process::Output {
                            stdout: vec![],
                            ..output
                        }))
                    }
                    Err(err) => Err(err),
                }
            })?;

            // Remember include files needed in this preprocessing step
            let mut include_files = HashMap::new();
            let mut markers = Markers::default();
            if preprocessor_key.is_some() {
                // Text that direct mode cannot read is a refused entry, not a failed compile
                // (review IN-02). The normal key hashes the text as far as it was read.
                let kept = process_preprocessed_file(
                    &absolute_input_path,
                    &cwd,
                    &mut preprocessor_result.stdout,
                    &mut include_files,
                    preprocessor_cache_mode_config,
                    start_of_compilation,
                    StandardFsAbstraction,
                    &mut markers,
                )
                .unwrap_or_else(|e| {
                    debug!("The preprocessed text cannot be read for direct mode: {e:#}");
                    Err(direct_rules::INCLUDE_NOT_MODELLED)
                });
                if let Err(rule) = kept {
                    debug!("Disabling preprocessor cache mode: {rule}");
                    refuse_entry(&mut decision, &mut preprocessor_key, rule, storage.as_ref());
                }
            }

            // CR-01: the direct key read the source before the preprocessor did. A source that
            // changed in between would map the key of one text to the result of another.
            if let Some(digest) = &source_digest {
                let inputs = DirectInputs::new(
                    absolute_input_path.to_path_buf(),
                    digest.clone(),
                    extra_files.clone(),
                    start_of_compilation,
                );
                if let Some(path) = inputs.changed(file_digests) {
                    debug!(
                        "[{}]: {} changed after the direct key read it, so no preprocessor \
                         cache entry",
                        self.parsed_args.output_pretty(),
                        path.display()
                    );
                    refuse_entry(
                        &mut decision,
                        &mut preprocessor_key,
                        direct_rules::TOO_NEW,
                        storage.as_ref(),
                    );
                }
            }

            trace!(
                "[{}]: Preprocessor output is {} bytes",
                self.parsed_args.output_pretty(),
                preprocessor_result.stdout.len()
            );

            entered = markers.entered;
            directives = markers.directives;
            unechoed = markers.unechoed;
            taken = markers.taken;
            (
                preprocessor_result.stdout,
                preprocessor_result.stderr,
                include_files,
            )
        } else {
            // No preprocessing is supported - input is already preprocessed
            (
                std::fs::read(absolute_input_path.as_path())?,
                Vec::new(),
                HashMap::new(),
            )
        };

        // Rule K: a `-D` value with a basedir that cannot reach the object leaves the key.
        let defines = path_defines::decide(&path_defines::Compile {
            args: &self.parsed_args,
            kind: self.compiler.kind(),
            rewrite_includes_only,
            cwd: &cwd,
            text: &preprocessor_output,
            stderr: &preprocessor_stderr,
            basedirs: &basedirs,
        });

        // The text can also give `AsWritten`: then no preprocessor cache entry either, as above.
        if matches!(defines, DefinesInKey::AsWritten(_)) {
            refuse_entry(
                &mut decision,
                &mut preprocessor_key,
                direct_rules::PATH_DEFINE,
                storage.as_ref(),
            );
        }

        // A basedir left in the text would give another folder an object that names this
        // one, so the key keeps the folders. No preprocessor cache entry either: it would lead
        // another folder to this key. A line of `-dI` with a basedir whose include the text
        // does not show entering its file counts as text: it can be a line of a raw string.
        let basedir_in_a_line =
            (taken.iter()).any(|line| !line.entered && holds_basedir(&line.text, &basedirs));
        let basedirs = if basedir_in_a_line || holds_basedir(&preprocessor_output, &basedirs) {
            debug!(
                "[{}]: a basedir is left in the preprocessed text, so the key keeps the folders",
                self.parsed_args.output_pretty()
            );
            refuse_entry(
                &mut decision,
                &mut preprocessor_key,
                direct_rules::BASEDIR_IN_TEXT,
                storage.as_ref(),
            );
            Cow::Owned(Vec::new())
        } else {
            basedirs
        };
        extra_hashes.extend(taken_digest(&taken, &basedirs));

        // Create an argument vector containing both common and arch args, to
        // use in creating a hash key
        let mut common_and_arch_args = self.parsed_args.common_args.clone();
        common_and_arch_args.extend(self.parsed_args.arch_args.clone());
        match defines {
            DefinesInKey::AsBefore => {}
            DefinesInKey::WithoutBasedirs => {
                debug!(
                    "[{}]: no path define reaches the text, so the basedirs leave the -D values",
                    self.parsed_args.output_pretty()
                );
                common_and_arch_args = path_defines::key_args(&common_and_arch_args, &basedirs);
            }
            DefinesInKey::AsWritten(reason) => {
                debug!(
                    "[{}]: the -D values go into the key as written: {reason}",
                    self.parsed_args.output_pretty()
                );
                common_and_arch_args.extend(path_defines::preprocessor_key_args(&self.parsed_args));
            }
        }

        let key = HashKeyParams::new(
            &self.executable_digest,
            self.parsed_args.language,
            &common_and_arch_args,
            &preprocessor_output,
        )
        .with_extra_hashes(&extra_hashes)
        .with_env_vars(&env_vars)
        .with_plusplus(self.compiler.plusplus())
        .with_basedirs(&basedirs)
        .with_defines_as_written(matches!(defines, DefinesInKey::AsWritten(_)))
        .with_assembler_digest(assembler_digest.as_deref())
        .with_input_file_name(hashed_input_file_name(
            self.parsed_args.language,
            &self.parsed_args.input,
        ))
        .compute();

        let mut direct_cache_type = if direct_attempted {
            DirectCacheType::Miss
        } else {
            DirectCacheType::NotAttempted
        };
        // Verify mode (D-02, D-03): the compile uses the key of the preprocessor output. The
        // same key: the entry is right and stays as it is. Another key: the entry is removed
        // before the new entry of this compile is put, the reason is logged and counted. But
        // another key from an input that changed during the compile (CR-01) says nothing about
        // the entry: the check failed (WR-01), and the entry stays.
        if let Some(verify) = verify_against {
            let changed_input = (verify.result_key != key)
                .then(|| {
                    let mut files = extra_files.clone();
                    files.extend(include_files.keys().cloned());
                    let digest = source_digest.clone().unwrap_or_default();
                    let inputs = DirectInputs::new(
                        absolute_input_path.to_path_buf(),
                        digest,
                        files,
                        start_of_compilation,
                    );
                    inputs.changed(file_digests).map(Path::to_path_buf)
                })
                .flatten();
            let outcome = if verify.result_key == key {
                debug!("Direct mode verify: the entry of {preprocessor_key:?} is right");
                preprocessor_key = None;
                DirectOutcome::VerifyOk
            } else if let Some(path) = changed_input {
                warn!(
                    "Direct mode verify: {}: {} changed during the compile, so the check \
                     failed; the entry stays",
                    absolute_input_path.display(),
                    path.display(),
                );
                refuse_entry(
                    &mut decision,
                    &mut preprocessor_key,
                    direct_rules::TOO_NEW,
                    storage.as_ref(),
                );
                DirectOutcome::VerifyFailed
            } else {
                let reason = verify.entry.explain(
                    &verify.result_key,
                    &include_files,
                    tree_root.as_deref(),
                    &cwd,
                );
                warn!(
                    "Direct mode verify: {}: the entry gives the result {}, the preprocessor \
                     gives {}; the entry is removed. Likely reason: {reason}",
                    absolute_input_path.display(),
                    verify.result_key,
                    key,
                );
                storage.remove_preprocessor_cache_entry(&verify.direct_key);
                DirectOutcome::VerifyMismatch
            };
            storage.record_direct(outcome);
            direct_cache_type = DirectCacheType::Verified { outcome };
        }

        // The shadow check (D-06): per include, the earlier folders of the search path that
        // had no file of its name. A compile whose search path is not known writes no entry.
        let shadows = if preprocessor_key.is_some() && !include_files.is_empty() {
            let shadows = shadows_of(
                creator,
                &self.executable,
                &self.executable_digest,
                &self.parsed_args,
                &cwd,
                &env_vars,
                storage.as_ref(),
                &entered,
                directives,
                unechoed,
                start_of_compilation,
            )
            .await;
            match shadows {
                Ok(shadows) => Some(shadows),
                Err(rule) => {
                    debug!("Disabling preprocessor cache mode: {rule}");
                    refuse_entry(&mut decision, &mut preprocessor_key, rule, storage.as_ref());
                    None
                }
            }
        } else {
            None
        };

        // What the compile checks again after it ran (CR-01): the source, the extra hash files
        // and the includes.
        let mut direct_inputs = source_digest.map(|digest| {
            let mut files = extra_files;
            files.extend(include_files.keys().cloned());
            DirectInputs::new(
                absolute_input_path.to_path_buf(),
                digest,
                files,
                start_of_compilation,
            )
        });

        // Cache the preprocessing step
        if let Some(preprocessor_key) = preprocessor_key
            && let Some(mut shadows) = shadows
            && !include_files.is_empty()
        {
            if let Some(inputs) = &mut direct_inputs {
                inputs.direct_key = Some(preprocessor_key.clone());
            }
            let mut preprocessor_cache_entry = PreprocessorCacheEntry::new();
            let mut files: Vec<_> = include_files
                .into_iter()
                .map(|(path, digest)| {
                    let shadow = shadows.includes.remove(&path).unwrap_or_default();
                    RecordedInclude {
                        digest,
                        path,
                        relative_spelling: shadow.relative,
                        absent: shadow.absent.into_iter().collect(),
                    }
                })
                .collect();
            files.sort_unstable_by(|a, b| a.path.cmp(&b.path));
            let probes: Vec<_> = shadows.probes.into_iter().collect();
            preprocessor_cache_entry.add_result_with_probes(
                &key,
                files,
                &shadows.folders,
                &probes,
                &basedirs,
                tree_root.as_deref(),
            );

            if let Err(e) = storage
                .put_preprocessor_cache_entry(&preprocessor_key, preprocessor_cache_entry)
                .await
            {
                debug!("Failed to update preprocessor cache: {}", e);
            }
        }

        // A compiler binary may be a symlink to another and so has the same digest, but that means
        // the toolchain will not contain the correct path to invoke the compiler! Add the compiler
        // executable path to try and prevent this
        let weak_toolchain_key = format!(
            "{}-{}",
            self.executable.to_string_lossy(),
            self.executable_digest
        );
        Ok(HashResult {
            key,
            compilation: Box::new(CCompilation {
                parsed_args: self.parsed_args.clone(),
                is_locally_preprocessed: true,
                preprocessor_stderr,
                #[cfg(feature = "dist-client")]
                preprocessed_input: preprocessor_output,
                executable: self.executable.clone(),
                compiler: self.compiler.clone(),
                cwd,
                env_vars,
                tree_root,
                direct_inputs,
            }),
            weak_toolchain_key,
            direct_cache_type,
        })
    }

    fn color_mode(&self) -> ColorMode {
        self.parsed_args.color_mode
    }

    fn output_pretty(&self) -> Cow<'_, str> {
        self.parsed_args.output_pretty()
    }

    fn box_clone(&self) -> Box<dyn CompilerHasher<T>> {
        Box::new((*self).clone())
    }

    fn language(&self) -> Language {
        self.parsed_args.language
    }
}

/// An entry that verify mode found: the compile checks it against the key of the preprocessor
/// output.
struct VerifyAgainst {
    /// The key of the entry.
    direct_key: String,
    /// The result that the entry gives.
    result_key: String,
    entry: PreprocessorCacheEntry,
}

const PRAGMA_GCC_PCH_PREPROCESS: &[u8] = b"pragma GCC pch_preprocess";
const HASH_31_COMMAND_LINE_NEWLINE: &[u8] = b"# 31 \"<command-line>\"\n";
const HASH_32_COMMAND_LINE_2_NEWLINE: &[u8] = b"# 32 \"<command-line>\" 2\n";

const COMPRESSED_CLANG_OFFLOAD_BUNDLE_MAGIC: &[u8] = b"CCOB";

/// A rule refused the entry of a compile after the preprocessor ran: no entry is written. Only
/// the first refusal of a compile that had a key is recorded; a compile refused before its
/// lookup has no key, and it was recorded then.
fn refuse_entry(
    decision: &mut Decision,
    preprocessor_key: &mut Option<String>,
    rule: &'static str,
    storage: &dyn Storage,
) {
    if preprocessor_key.take().is_some() && decision.refuse(rule) {
        storage.record_direct(DirectOutcome::EntryRefused(rule));
    }
}

/// The shadow check of a compile: its search list (the folders of its arguments and
/// environment, and the list of one `-E -v` run, kept in the storage's memo), per entered
/// file the earlier folders that have no file of its name, and the answer of each literal
/// `__has_include` probe (D-17). `Err` names the rule that refuses the entry: a run of `-E -v`
/// that fails, or an entered file with no include directive of `-dI` before it (`unechoed`),
/// is `include_not_modelled`; parts of probe names that token pasting can join are `probe`.
/// With no entered file and no probe, there is nothing to check and no run. `directives`
/// holds the includes and probes of each recorded file and the include directives of `-dI`;
/// those of the source are added here.
#[allow(clippy::too_many_arguments)]
async fn shadows_of<T: CommandCreatorSync>(
    creator: &T,
    executable: &Path,
    executable_digest: &str,
    parsed_args: &ParsedArguments,
    cwd: &Path,
    env_vars: &[(OsString, OsString)],
    storage: &dyn Storage,
    entered: &[Entered],
    mut directives: Vec<Directives>,
    unechoed: bool,
    start_of_compilation: std::time::SystemTime,
) -> std::result::Result<Shadows, &'static str> {
    let input = cwd.join(&parsed_args.input);
    match std::fs::read(&input) {
        Ok(text) => {
            let scan = direct_rules::scan_text(&text);
            directives.push(Directives {
                includes: scan.includes,
                probes: scan.probes,
                name_parts: scan.name_parts,
                macro_probes: scan.macro_probes,
                defined: scan.defined,
                aliases: scan.aliases,
                scanned: true,
                path: input,
            });
        }
        Err(e) => {
            debug!("Failed to read {}: {e}", input.display());
            return Err(direct_rules::INCLUDE_NOT_MODELLED);
        }
    }
    let aliases = read_aliases(&mut directives, parsed_args)?;
    let args = (parsed_args.preprocessor_args.iter())
        .chain(&parsed_args.common_args)
        .chain(&parsed_args.arch_args);
    let mut parts = direct_rules::name_parts_of_arguments(args.map(OsString::as_os_str), &aliases);
    parts.extend(
        directives
            .iter()
            .flat_map(|file| file.name_parts.iter().cloned()),
    );
    if direct_rules::name_parts_make_a_probe(parts.iter().map(Vec::as_slice), &aliases) {
        debug!("Token pasting can make a probe name, so no preprocessor cache entry");
        return Err(direct_rules::PROBE);
    }
    if unechoed {
        debug!("An include ran with no -dI line, so no preprocessor cache entry");
        return Err(direct_rules::INCLUDE_NOT_MODELLED);
    }
    let macro_probes = (directives.iter()).any(|file| !file.macro_probes.is_empty());
    // `-imacros` defines macros from a file whose text the entry may not scan.
    if macro_probes
        && (user_args_of(parsed_args).iter())
            .any(|arg| arg.as_encoded_bytes().starts_with(b"-imacros"))
    {
        debug!("A probe in a macro body with -imacros, so no preprocessor cache entry");
        return Err(direct_rules::PROBE);
    }
    // No file was entered through a search (a marker with the flag 1) and no file probes one:
    // nothing to check.
    if entered.is_empty() && !macro_probes && directives.iter().all(|file| file.probes.is_empty()) {
        return Ok(Shadows::default());
    }
    let Some(language) = parsed_args.language.to_gcc_arg() else {
        return Err(direct_rules::INCLUDE_NOT_MODELLED);
    };
    let args = include_args(
        &parsed_args.preprocessor_args,
        &parsed_args.common_args,
        &parsed_args.arch_args,
    );
    let key = SearchListKey::new(executable_digest, language, args, cwd, env_vars);
    let probe = || probe_builtin_folders(creator, executable, &key, env_vars);
    let builtin = match storage.search_lists() {
        Some(memo) => memo.get_or_probe(key.clone(), probe).await,
        None => probe().await.map(Arc::new),
    };
    let Some(builtin) = builtin else {
        debug!("No search list for {executable:?}, so no preprocessor cache entry");
        return Err(direct_rules::INCLUDE_NOT_MODELLED);
    };
    if macro_probes {
        record_macro_probes(&mut directives, &builtin.predefined, parsed_args)?;
    }
    let list = SearchList::new(&builtin, user_folders(&user_args_of(parsed_args), env_vars));
    search_list::shadows(&list, entered, &directives, cwd, start_of_compilation)
}

/// The aliases of probe names (see [`direct_rules::Alias`]) of all files of a compile, and the
/// probes through them. An alias can be defined in one file and used in another, so each file
/// whose text was scanned is read and scanned again with all the aliases: its probes, probes of
/// macro bodies and parts of probe names are then those of that scan. `Err` names the rule that
/// refuses the entry: a use of an alias that the scan cannot read, an alias name in an argument
/// (`-DHAS2=HAS`), or one name that is an alias of both probe names, is `probe`; a file that
/// cannot be read again is `include_not_modelled`. A file that changed since its first read
/// has a time of change after the start of the compile, so the check after the compile
/// (`DirectInputs::changed`) writes no entry. With no alias, nothing is read.
fn read_aliases(
    directives: &mut [Directives],
    parsed_args: &ParsedArguments,
) -> std::result::Result<Vec<direct_rules::Alias>, &'static str> {
    let Some(aliases) =
        direct_rules::merge_aliases(directives.iter().flat_map(|file| file.aliases.iter()))
    else {
        debug!("A name is an alias of __has_include and of __has_include_next");
        return Err(direct_rules::PROBE);
    };
    if aliases.is_empty() {
        return Ok(aliases);
    }
    let args = (parsed_args.preprocessor_args.iter())
        .chain(&parsed_args.common_args)
        .chain(&parsed_args.arch_args);
    if direct_rules::alias_in_arguments(args.map(OsString::as_os_str), &aliases) {
        debug!("An argument has the name of an alias of a probe name");
        return Err(direct_rules::PROBE);
    }
    for file in directives.iter_mut().filter(|file| file.scanned) {
        let text = match read_regular_file(&file.path) {
            Ok((text, _)) => text,
            Err(e) => {
                debug!("Failed to read {} again: {e:#}", file.path.display());
                return Err(direct_rules::INCLUDE_NOT_MODELLED);
            }
        };
        let scan = direct_rules::scan_text_with_aliases(&text, &aliases);
        if scan.non_literal_probe {
            debug!(
                "{} uses an alias of a probe name in a form that the scan cannot read",
                file.path.display()
            );
            return Err(direct_rules::PROBE);
        }
        file.probes = scan.probes;
        file.macro_probes = scan.macro_probes;
        file.name_parts = scan.name_parts;
    }
    Ok(aliases)
}

/// The preprocessor and common arguments of a compile.
fn user_args_of(parsed_args: &ParsedArguments) -> Vec<OsString> {
    let mut user_args = parsed_args.preprocessor_args.clone();
    user_args.extend(parsed_args.common_args.iter().cloned());
    user_args
}

/// Move each angle probe of a `#define` body (see [`direct_rules::MacroProbe`]) to the probes of
/// its file, if no identifier of its name can be a macro of the compile: a macro that the
/// compiler defines (`predefined`, from `-dM`), a `-D` or `-U` name, or a name that a
/// `#define` of the source or of any header defines. Else `Err(PROBE)`. With no known
/// predefined macros, no name is known to be free of them.
fn record_macro_probes(
    directives: &mut [Directives],
    predefined: &[Vec<u8>],
    parsed_args: &ParsedArguments,
) -> std::result::Result<(), &'static str> {
    if predefined.is_empty() {
        debug!("No predefined macros, so a probe in a macro body gives no entry");
        return Err(direct_rules::PROBE);
    }
    let args = (parsed_args.preprocessor_args.iter())
        .chain(&parsed_args.common_args)
        .chain(&parsed_args.arch_args);
    let mut macros: HashSet<Vec<u8>> = predefined.iter().cloned().collect();
    macros.extend(direct_rules::define_names(args.map(OsString::as_os_str)));
    macros.extend(
        directives
            .iter()
            .flat_map(|file| file.defined.iter().cloned()),
    );
    for file in directives.iter_mut() {
        for found in std::mem::take(&mut file.macro_probes) {
            if let Some(name) = (found.identifiers.iter()).find(|name| macros.contains(*name)) {
                debug!(
                    "{} has a probe in a macro body whose name has the macro {}",
                    file.path.display(),
                    String::from_utf8_lossy(name)
                );
                return Err(direct_rules::PROBE);
            }
            file.probes.push(found.probe);
        }
    }
    Ok(())
}

/// An entry that cannot be read, such as one truncated by a crash, is a miss
/// rather than a failed compilation: the miss path overwrites it.
fn read_preprocessor_cache_entry(
    mut entry: impl io::Read,
    key: &str,
) -> Option<PreprocessorCacheEntry> {
    let mut buf = vec![];
    let result = entry
        .read_to_end(&mut buf)
        .map_err(Into::into)
        .and_then(|_| PreprocessorCacheEntry::read(&buf));
    match result {
        Ok(entry) => Some(entry),
        Err(e) => {
            debug!("Ignoring unreadable preprocessor cache entry {key}: {e}");
            None
        }
    }
}

/// Whether a step of [`process_preprocessed_file`] keeps preprocessor cache mode on: `Err`
/// names the rule (see `direct_rules`) that turns it off.
type Kept = std::result::Result<(), &'static str>;

/// Remember the include files in the preprocessor output if it can be cached, and the files
/// that the compiler entered in `markers`.
/// Returns the rule that disables preprocessor cache mode, if one does.
#[allow(clippy::too_many_arguments)]
fn process_preprocessed_file(
    input_file: &Path,
    cwd: &Path,
    bytes: &mut Vec<u8>,
    included_files: &mut HashMap<PathBuf, String>,
    config: PreprocessorCacheModeConfig,
    time_of_compilation: std::time::SystemTime,
    fs_impl: impl PreprocessorFSAbstraction,
    markers: &mut Markers,
) -> Result<Kept> {
    if bytes.starts_with(COMPRESSED_CLANG_OFFLOAD_BUNDLE_MAGIC) {
        debug!("Found compressed Clang offload bundle in preprocessor output");
        return Ok(Err(direct_rules::INCLUDE_NOT_MODELLED));
    }
    // The include directives of `-dI`, first: they leave the text before any rule reads it.
    let (echoes, taken) = take_include_echoes(bytes);
    markers.taken = taken;
    let mut echoes = echoes.into_iter().peekable();
    // The assembler reads a file that no line marker names, and finding out which file is too
    // hard, so no entry.
    if direct_rules::assembler_reads_file(bytes) {
        debug!("Found .incbin or .include in the preprocessor output");
        return Ok(Err(direct_rules::INCBIN));
    }

    let mut start = 0;
    let mut hash_start = 0;
    let total_len = bytes.len();
    let mut digest = Digest::new();
    let mut normalized_include_paths: HashMap<Vec<u8>, Option<Vec<u8>>> = HashMap::new();
    // There must be at least 7 characters (# 1 "x") left to potentially find an
    // include file path.
    while start < total_len.saturating_sub(7) {
        let mut slice = &bytes[start..];
        // Check if we look at a line containing the file name of an included file.
        // At least the following formats exist (where N is a positive integer):
        //
        // GCC:
        //
        //   # N "file"
        //   # N "file" N
        //   #pragma GCC pch_preprocess "file"
        //
        // HP's compiler:
        //
        //   #line N "file"
        //
        // AIX's compiler:
        //
        //   #line N "file"
        //   #line N
        //
        // Note that there may be other lines starting with '#' left after
        // preprocessing as well, for instance "#    pragma".
        if slice[0] == b'#'
        // GCC:
        && ((slice[1] == b' ' && slice[2] >= b'0' && slice[2] <= b'9')
            // GCC precompiled header:
            || slice[1..].starts_with(PRAGMA_GCC_PCH_PREPROCESS)
            // HP/AIX:
            || slice[1..].starts_with(b"line "))
        && (start == 0 || bytes[start - 1] == b'\n')
        {
            // An include directive of `-dI` belongs to the file that the compiler is in before
            // the next marker.
            while let Some((_, include)) = echoes.next_if(|(at, _)| *at < start) {
                markers.echo(cwd, include);
            }
            match process_preprocessor_line(
                input_file,
                cwd,
                included_files,
                config,
                time_of_compilation,
                bytes,
                start,
                hash_start,
                &mut digest,
                total_len,
                &mut normalized_include_paths,
                &fs_impl,
                markers,
            )? {
                ControlFlow::Continue((s, h)) => {
                    start = s;
                    hash_start = h;
                }
                ControlFlow::Break((s, h, kept)) => {
                    if kept.is_err() {
                        return Ok(kept);
                    }
                    start = s;
                    hash_start = h;
                    continue;
                }
            }
        } else if slice.starts_with(b"___________") && (start == 0 || bytes[start - 1] == b'\n') {
            // Unfortunately the distcc-pump wrapper outputs standard output lines:
            // __________Using distcc-pump from /usr/bin
            // __________Using # distcc servers in pump mode
            // __________Shutting down distcc-pump include server
            digest.update(&bytes[hash_start..start]);
            while start < total_len && slice[0] != b'\n' {
                start += 1;
                if start < total_len {
                    slice = &bytes[start..];
                }
            }
            slice = &bytes[start..];
            if slice[0] == b'\n' {
                start += 1;
            }
            hash_start = start;
            continue;
        } else {
            start += 1;
        }
    }
    digest.update(&bytes[hash_start..]);
    for (_, include) in echoes {
        markers.echo(cwd, include);
    }

    // Text that ends inside an include is partial output (PITFALLS 3): it does not show every
    // file that the compile reads.
    if !markers.back_at_the_main_file() {
        debug!("The preprocessed text ends inside an include");
        return Ok(Err(direct_rules::INCLUDE_NOT_MODELLED));
    }
    Ok(Ok(()))
}

/// The include directives that `-dI` wrote (see `direct_rules::include_echo`), each with the
/// place of its line in the text that is left. Each such line leaves the text and only its end
/// of line stays, so the line numbers do not change: the rule of the path defines does not see
/// the lines, and the text does not hold the length of a name. Also the lines as they were (see
/// [`TakenLine`]): the key of the result must hold them (see [`taken_digest`]), because a line
/// of a raw string can look the same.
fn take_include_echoes(
    bytes: &mut Vec<u8>,
) -> (Vec<(usize, direct_rules::IncludeDirective)>, Vec<TakenLine>) {
    let mut found = vec![];
    let mut taken = vec![];
    // The text that is left is written over the text from the start: `kept` bytes so far.
    let mut kept = 0;
    let mut start = 0;
    let mut line = 0;
    while start < bytes.len() {
        let end = memchr::memchr(b'\n', &bytes[start..]).map_or(bytes.len(), |n| start + n);
        // The end of the line, with its newline if it has one.
        let next = (end + 1).min(bytes.len());
        let echo = (bytes[start] == b'#')
            .then(|| direct_rules::include_echo(&bytes[start..end]))
            .flatten();
        let from = match echo {
            Some(include) => {
                taken.push(TakenLine {
                    line,
                    text: bytes[start..end].to_vec(),
                    entered: enters_file(&bytes[next..], &include.name),
                });
                found.push((kept, include));
                end
            }
            None => start,
        };
        bytes.copy_within(from..next, kept);
        kept += next - from;
        start = next;
        line += 1;
    }
    bytes.truncate(kept);
    (found, taken)
}

/// True when the first line of `rest` that is neither blank nor a marker that only sets the
/// line (Clang writes one after an include line) is the line marker (`# <n> "<name>"` with the
/// flag 1) with which the compiler enters the file `name`, spelled as the include spells it. A
/// found include (a name with no folder, or one of a search folder) has a marker with another
/// spelling, so it is not entered: such a name holds no basedir.
fn enters_file(rest: &[u8], name: &[u8]) -> bool {
    for line in rest.split(|&b| b == b'\n') {
        if line.trim_ascii().is_empty() {
            continue;
        }
        let Some((path, flags)) = marker_parts(line) else {
            return false;
        };
        if flags.trim_ascii().is_empty() {
            continue;
        }
        return path == name && flags.split(|&b| b == b' ').any(|flag| flag == b"1");
    }
    false
}

/// The path (as written, between the quotes) and the flags of the line marker
/// `# <n> "<path>" <flags>`, or `None` when `line` is not one.
fn marker_parts(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let after = line.strip_prefix(b"# ")?;
    let digits = after.iter().take_while(|b| b.is_ascii_digit()).count();
    let rest = after[digits..].strip_prefix(b" \"")?;
    // The flags hold no quote, so the last quote ends the path.
    let close = memchr::memrchr(b'"', rest)?;
    (digits > 0).then(|| (&rest[..close], &rest[close + 1..]))
}

/// The digest of the lines that [`take_include_echoes`] took out of the text, for the key of
/// the result, or `None` when there were none. Each line goes in with its number, and a line
/// whose include entered its file with the basedirs taken out, as the key takes them out of
/// the rest of the text: so the key of a compile is the same in each folder of the project.
/// A basedir in another line keeps the folders in the key (see the basedir check).
fn taken_digest(taken: &[TakenLine], basedirs: &[Vec<u8>]) -> Option<String> {
    if taken.is_empty() {
        return None;
    }
    let mut digest = Digest::new();
    for line in taken {
        let text = match line.entered {
            true => strip_basedirs(&line.text, basedirs),
            false => Cow::Borrowed(&line.text[..]),
        };
        digest.update(format!("{}:{}:", line.line, text.len()).as_bytes());
        digest.update(&text);
    }
    Some(digest.finish())
}

/// What to do after handling a preprocessor number line.
/// The `Break` variant is `(start, hash_start, kept)`: `kept` is `Err(rule)` when preprocessor
/// cache mode must be disabled.
/// The `Continue` variant is `(start, hash_start)`.
type PreprocessedLineAction = ControlFlow<(usize, usize, Kept), (usize, usize)>;

#[allow(clippy::too_many_arguments)]
fn process_preprocessor_line(
    input_file: &Path,
    cwd: &Path,
    included_files: &mut HashMap<PathBuf, String>,
    config: PreprocessorCacheModeConfig,
    time_of_compilation: std::time::SystemTime,
    bytes: &mut [u8],
    mut start: usize,
    mut hash_start: usize,
    digest: &mut Digest,
    total_len: usize,
    normalized_include_paths: &mut HashMap<Vec<u8>, Option<Vec<u8>>>,
    fs_impl: &impl PreprocessorFSAbstraction,
    markers: &mut Markers,
) -> Result<PreprocessedLineAction> {
    let mut slice = &bytes[start..];
    // Workarounds for preprocessor linemarker bugs in GCC version 6.
    if slice.get(2) == Some(&b'3') {
        if slice.starts_with(HASH_31_COMMAND_LINE_NEWLINE) {
            // Bogus extra line with #31, after the regular #1:
            // Ignore the whole line, and continue parsing.
            digest.update(&bytes[hash_start..start]);
            while start < hash_start && slice[0] != b'\n' {
                start += 1;
            }
            start += 1;
            hash_start = start;
            return Ok(ControlFlow::Break((start, hash_start, Ok(()))));
        } else if slice.starts_with(HASH_32_COMMAND_LINE_2_NEWLINE) {
            // Bogus wrong line with #32, instead of regular #1:
            // Replace the line number with the usual one.
            digest.update(&bytes[hash_start..start]);
            start += 1;
            bytes[start..=start + 2].copy_from_slice(b"# 1");
            hash_start = start;
            slice = &bytes[start..];
        }
    }
    while start < total_len && slice[0] != b'"' && slice[0] != b'\n' {
        start += 1;
        if start < total_len {
            slice = &bytes[start..];
        }
    }
    slice = &bytes[start..];
    if start < total_len && slice[0] == b'\n' {
        // a newline before the quotation mark -> no match
        return Ok(ControlFlow::Break((start, hash_start, Ok(()))));
    }
    start += 1;
    if start >= total_len {
        bail!("Failed to parse included file path");
    }
    // `start` points to the beginning of an include file path
    digest.update(&bytes[hash_start..start]);
    hash_start = start;
    slice = &bytes[start..];
    while start < total_len && slice[0] != b'"' {
        start += 1;
        if start < total_len {
            slice = &bytes[start..];
        }
    }
    if start == hash_start {
        // Skip empty file name.
        return Ok(ControlFlow::Break((start, hash_start, Ok(()))));
    }
    // Look for preprocessor flags, after the "filename".
    let mut system = false;
    let mut pointer = start + 1;
    while pointer < total_len && bytes[pointer] != b'\n' {
        if bytes[pointer] == b'3' {
            // System header.
            system = true;
        }
        pointer += 1;
    }

    // `hash_start` and `start` span the include file path. The marker as the compiler wrote it,
    // and its flags, are for the shadow check (see `search_list::Markers`).
    let marker = bytes[hash_start..start].to_vec();
    let flags = bytes.get(start + 1..pointer).unwrap_or_default();
    let includer_folder = markers.line(&marker, flags);
    let include_path = &bytes[hash_start..start];
    // We need to normalize the path now since it's part of the
    // hash and since we need to deduplicate the include files.
    // We cache the results since they are often quite a bit repeated.
    let include_path: &[u8] = if let Some(opt) = normalized_include_paths.get(include_path) {
        match opt {
            Some(normalized) => normalized,
            None => include_path,
        }
    } else {
        let path_buf = decode_path(include_path)?;
        // `normalize_path` drops a `..` that has nothing left to pop, so a relative path that
        // leaves the working folder (`../src/h.h` from a build folder) would name `src/h.h`
        // below it: another file, or none. Such a path is joined to the working folder first.
        let normalized = if path_buf.is_relative()
            && path_buf
                .components()
                .any(|c| c == std::path::Component::ParentDir)
        {
            normalize_path(&cwd.join(&path_buf))
        } else {
            normalize_path(&path_buf)
        };
        if normalized == path_buf {
            // `None` is a marker that the normalization is the same
            normalized_include_paths.insert(include_path.to_owned(), None);
            include_path
        } else {
            let mut encoded = Vec::with_capacity(include_path.len());
            encode_path(&mut encoded, &normalized)?;
            normalized_include_paths.insert(include_path.to_owned(), Some(encoded));
            // No entry API on hashmaps, so we need to query again
            normalized_include_paths
                .get(include_path)
                .unwrap()
                .as_ref()
                .unwrap()
        }
    };

    let kept = remember_include_file(
        include_path,
        input_file,
        cwd,
        included_files,
        &mut markers.directives,
        digest,
        system,
        config,
        time_of_compilation,
        fs_impl,
    )?;
    if kept.is_err() {
        return Ok(ControlFlow::Break((start, hash_start, kept)));
    }
    // A file the compiler entered: the shadow check needs its marker and its includer.
    if let Some(includer_folder) = includer_folder
        && !search_list::is_pseudo_file(&marker)
    {
        let path = include_file_path(include_path, cwd)?;
        if included_files.contains_key(&path) {
            markers.entered.push(Entered {
                marker,
                includer_folder,
                path,
            });
        } else if path != input_file
            && path != normalize_path(input_file)
            && !(system && config.skip_system_headers)
        {
            // A file was entered and not recorded (a folder): the entry would not model it.
            debug!("Entered {} and did not record it", path.display());
            let kept = Err(direct_rules::INCLUDE_NOT_MODELLED);
            return Ok(ControlFlow::Break((start, hash_start, kept)));
        }
    }
    // Everything of interest between hash_start and start has been hashed now.
    hash_start = start;
    Ok(ControlFlow::Continue((start, hash_start)))
}

/// Copied from cargo.
///
/// Normalize a path, removing things like `.` and `..`.
///
/// CAUTION: This does not resolve symlinks (unlike
/// [`std::fs::canonicalize`]).
pub fn normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut components = path.components().peekable();
    let mut ret = if let Some(c @ Component::Prefix(..)) = components.peek().copied() {
        components.next();
        PathBuf::from(c.as_os_str())
    } else {
        PathBuf::new()
    };

    for component in components {
        match component {
            Component::Prefix(..) => unreachable!(),
            Component::RootDir => {
                ret.push(component.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                ret.pop();
            }
            Component::Normal(c) => {
                ret.push(c);
            }
        }
    }
    ret
}

/// Limited abstraction of `std::fs::Metadata`, allowing us to create fake
/// values during testing.
#[derive(Debug, Eq, PartialEq, Clone)]
struct PreprocessorFileMetadata {
    is_dir: bool,
    is_file: bool,
    modified: Option<Timestamp>,
    ctime_or_creation: Option<Timestamp>,
}

impl From<std::fs::Metadata> for PreprocessorFileMetadata {
    fn from(meta: std::fs::Metadata) -> Self {
        Self {
            is_dir: meta.is_dir(),
            is_file: meta.is_file(),
            modified: meta.modified().ok().map(Into::into),
            ctime_or_creation: meta.ctime_or_creation().ok(),
        }
    }
}

/// An abstraction to filesystem access for use during the preprocessor
/// caching phase, to make testing easier.
///
/// This may help non-local preprocessor caching in the future, if it ends up
/// being viable.
trait PreprocessorFSAbstraction {
    fn metadata(&self, path: impl AsRef<Path>) -> io::Result<PreprocessorFileMetadata> {
        std::fs::metadata(path).map(Into::into)
    }

    fn open(&self, path: impl AsRef<Path>) -> io::Result<Box<dyn std::io::Read>> {
        Ok(Box::new(std::fs::File::open(path)?))
    }
}

/// Provides filesystem access with the expected standard library functions.
struct StandardFsAbstraction;

impl PreprocessorFSAbstraction for StandardFsAbstraction {}

/// The path under which an entry records the include file that a line marker names (after
/// the `..` rule of `process_preprocessor_line`): without a leading `./` (Clang writes
/// `./header.h`), and joined to the working folder when relative.
fn include_file_path(mut path: &[u8], cwd: &Path) -> Result<PathBuf> {
    // Canonicalize path for comparison; Clang uses ./header.h.
    #[cfg(windows)]
    {
        if path.starts_with(br".\") || path.starts_with(b"./") {
            path = &path[2..];
        }
    }
    #[cfg(not(windows))]
    {
        if path.starts_with(b"./") {
            path = &path[2..];
        }
    }
    let path = decode_path(path).context("failed to decode path")?;
    Ok(if path.is_relative() {
        cwd.join(path)
    } else {
        path
    })
}

// Returns false if the include file was "too new" (meaning modified during or
// after the start of the compilation) and therefore should disable
// the preprocessor cache mode, otherwise true.
#[allow(clippy::too_many_arguments)]
fn remember_include_file(
    path: &[u8],
    input_file: &Path,
    cwd: &Path,
    included_files: &mut HashMap<PathBuf, String>,
    directives: &mut Vec<Directives>,
    digest: &mut Digest,
    system: bool,
    config: PreprocessorCacheModeConfig,
    time_of_compilation: std::time::SystemTime,
    fs_impl: &impl PreprocessorFSAbstraction,
) -> Result<Kept> {
    // TODO if precompiled header.
    if path.len() >= 2 && path[0] == b'<' && path[path.len() - 1] == b'>' {
        // Typically <built-in> or <command-line>.
        digest.update(path);
        return Ok(Ok(()));
    }

    if system && config.skip_system_headers {
        // Don't remember this system header, only hash its path.
        digest.update(path);
        return Ok(Ok(()));
    }

    let original_path = path;
    let path = include_file_path(path, cwd)?;
    if path != cwd || config.hash_working_directory {
        digest.update(original_path);
    }

    if included_files.contains_key(&path) {
        // Already known include file
        return Ok(Ok(()));
    }

    if path == input_file || path == normalize_path(input_file) {
        // Don't remember the input file. Its path can hold a `..` (`build/../src/x.c`), which
        // the include path has lost.
        return Ok(Ok(()));
    }
    let meta = match fs_impl.metadata(&path) {
        Ok(meta) => meta,
        Err(e) => {
            debug!("Failed to stat include file {}: {}", path.display(), e);
            return Ok(Err(direct_rules::INCLUDE_NOT_MODELLED));
        }
    };
    if meta.is_dir {
        // Ignore directory, typically $PWD.
        return Ok(Ok(()));
    }
    if !meta.is_file {
        // Device, pipe, socket or other strange creature.
        debug!("Non-regular include file {}", path.display());
        return Ok(Err(direct_rules::INCLUDE_NOT_MODELLED));
    }

    // TODO add an option to ignore some header files?
    if include_is_too_new(&path, &meta, time_of_compilation) {
        return Ok(Err(direct_rules::TOO_NEW));
    }

    // Let's hash the include file content.
    let mut file = match fs_impl.open(&path) {
        Ok(file) => file,
        Err(e) => {
            debug!("Failed to open header file {}: {}", path.display(), e);
            return Ok(Err(direct_rules::INCLUDE_NOT_MODELLED));
        }
    };
    let mut text = Vec::new();
    if let Err(e) = io::Read::read_to_end(&mut file, &mut text) {
        debug!("Failed to read header file {}: {}", path.display(), e);
        return Ok(Err(direct_rules::INCLUDE_NOT_MODELLED));
    }
    let (file_digest, scan) = digest_and_scan(&text);

    // The text of each include, system headers too: a time macro, `#embed` or `__has_embed`,
    // or a `__has_include` whose name a macro makes. Only the time rule follows
    // `ignore_time_macros`.
    if let Some(rule) = scan.refusal(!config.ignore_time_macros) {
        debug!("Header file {} refuses direct mode: {rule}", path.display());
        return Ok(Err(rule));
    }

    directives.push(Directives {
        path: path.clone(),
        includes: scan.includes,
        probes: scan.probes,
        name_parts: scan.name_parts,
        macro_probes: scan.macro_probes,
        defined: scan.defined,
        aliases: scan.aliases,
        scanned: true,
    });
    included_files.insert(path, file_digest);

    Ok(Ok(()))
}

/// Opt out of preprocessor cache mode because of a race condition.
///
/// The race condition consists of these events:
///
/// - the preprocessor is run
/// - an include file is modified by someone
/// - the new include file is hashed by sccache
/// - the real compiler is run on the preprocessor's output, which contains
///   data from the old header file
/// - the wrong object file is stored in the cache.
fn include_is_too_new(
    path: &Path,
    meta: &PreprocessorFileMetadata,
    time_of_compilation: std::time::SystemTime,
) -> bool {
    // The comparison using >= is intentional, due to a possible race between
    // starting compilation and writing the include file.
    if let Some(mtime) = meta.modified
        && mtime >= time_of_compilation.into()
    {
        debug!("Include file {} is too new", path.display());
        return true;
    }

    // The same >= logic as above applies to the change time of the file.
    if let Some(ctime) = meta.ctime_or_creation
        && ctime >= time_of_compilation.into()
    {
        debug!("Include file {} is too new", path.display());
        return true;
    }

    false
}

// Used as "preprocessed code" when no preprocessing was done so that compilation fails. That should never
// happen though because, where necessary, the situation is detected and preprocessing is *then* done to
// salvage the situation. Previously, an empty u8 vector was used, which is unfortunately a valid C and C++
// compilation unit and caused errors that only surfaced when linking: the symbols expected from the
// compilation unit were of course not produced.
#[cfg(feature = "dist-client")]
const PREPROCESSING_SKIPPED_COMPILE_POISON: &[u8] = b"([{SCCACHE -*-* INVALID_C_CPP_CODE([{\"";

impl<T: CommandCreatorSync, I: CCompilerImpl> Compilation<T> for CCompilation<I> {
    fn generate_compile_commands(
        &self,
        path_transformer: &mut dist::PathTransformer,
        rewrite_includes_only: bool,
    ) -> Result<(
        Box<dyn CompileCommand<T>>,
        Option<dist::CompileCommand>,
        Cacheable,
    )> {
        self.compiler.generate_compile_commands(
            path_transformer,
            &self.executable,
            &self.parsed_args,
            &self.cwd,
            &self.env_vars,
            rewrite_includes_only,
        )
    }

    #[cfg(feature = "dist-client")]
    fn into_dist_packagers(
        self: Box<Self>,
        path_transformer: dist::PathTransformer,
    ) -> Result<DistPackagers> {
        let CCompilation {
            parsed_args,
            cwd,
            preprocessed_input,
            executable,
            compiler,
            ..
        } = *self;
        trace!("Dist inputs: {:?}", parsed_args.input);

        let input_path = cwd.join(&parsed_args.input);
        let inputs_packager = Box::new(CInputsPackager {
            input_path,
            preprocessed_input,
            path_transformer,
            extra_dist_files: parsed_args.extra_dist_files,
            extra_hash_files: parsed_args.extra_hash_files,
        });
        let toolchain_packager = Box::new(CToolchainPackager {
            executable,
            kind: compiler.kind(),
        });
        let outputs_rewriter = Box::new(NoopOutputsRewriter);
        Ok((inputs_packager, toolchain_packager, outputs_rewriter))
    }

    fn is_locally_preprocessed(&self) -> bool {
        self.is_locally_preprocessed
    }

    fn direct_inputs(&self) -> Option<DirectInputs> {
        self.direct_inputs.clone()
    }

    fn depfile_root(&self) -> Option<&Path> {
        self.tree_root.as_deref()
    }

    fn depfile_target(&self) -> Option<Vec<u8>> {
        // MSVC flags are not make flags: its `-MT` picks a runtime library.
        if self.compiler.kind() == CCompilerKind::Msvc {
            return None;
        }
        dependency_target(&self.parsed_args.dependency_args)
    }

    fn cached_stdout(&self, stdout: Vec<u8>) -> Vec<u8> {
        if !self.is_locally_preprocessed {
            return stdout;
        }
        self.compiler
            .cached_stdout(&self.parsed_args, stdout, &self.preprocessor_stderr)
    }

    fn outputs<'a>(&'a self) -> Box<dyn Iterator<Item = FileObjectSource> + 'a> {
        Box::new(
            self.parsed_args
                .outputs
                .iter()
                .map(|(k, output)| FileObjectSource {
                    key: k.to_string(),
                    path: output.path.clone(),
                    optional: output.optional,
                }),
        )
    }
}

#[cfg(feature = "dist-client")]
struct CInputsPackager {
    input_path: PathBuf,
    path_transformer: dist::PathTransformer,
    preprocessed_input: Vec<u8>,
    extra_dist_files: Vec<PathBuf>,
    extra_hash_files: Vec<PathBuf>,
}

#[cfg(feature = "dist-client")]
impl pkg::InputsPackager for CInputsPackager {
    fn write_inputs(self: Box<Self>, wtr: &mut dyn io::Write) -> Result<dist::PathTransformer> {
        let CInputsPackager {
            input_path,
            mut path_transformer,
            preprocessed_input,
            extra_dist_files,
            extra_hash_files,
        } = *self;

        let mut builder = tar::Builder::new(wtr);

        {
            let input_path = pkg::simplify_path(&input_path)?;
            let dist_input_path = path_transformer.as_dist(&input_path).with_context(|| {
                format!("unable to transform input path {}", input_path.display())
            })?;

            let mut file_header = pkg::make_tar_header(&input_path, &dist_input_path)?;
            file_header.set_size(preprocessed_input.len() as u64); // The metadata is from non-preprocessed
            file_header.set_cksum();
            builder.append(&file_header, preprocessed_input.as_slice())?;
        }

        for input_path in extra_hash_files.iter().chain(extra_dist_files.iter()) {
            let input_path = pkg::simplify_path(input_path)?;

            if !super::CAN_DIST_DYLIBS
                && input_path
                    .extension()
                    .is_some_and(|ext| ext == std::env::consts::DLL_EXTENSION)
            {
                bail!(
                    "Cannot distribute dylib input {} on this platform",
                    input_path.display()
                )
            }

            let dist_input_path = path_transformer.as_dist(&input_path).with_context(|| {
                format!("unable to transform input path {}", input_path.display())
            })?;

            let mut file = io::BufReader::new(fs::File::open(&input_path)?);
            let mut output = vec![];
            io::copy(&mut file, &mut output)?;

            let mut file_header = pkg::make_tar_header(&input_path, &dist_input_path)?;
            file_header.set_size(output.len() as u64);
            file_header.set_cksum();
            builder.append(&file_header, &*output)?;
        }

        // Finish archive
        let _ = builder.into_inner();
        Ok(path_transformer)
    }
}

#[cfg(feature = "dist-client")]
#[allow(unused)]
struct CToolchainPackager {
    executable: PathBuf,
    kind: CCompilerKind,
}

#[cfg(feature = "dist-client")]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
impl pkg::ToolchainPackager for CToolchainPackager {
    fn write_pkg(self: Box<Self>, f: fs::File) -> Result<()> {
        use std::os::unix::ffi::OsStringExt;

        info!("Generating toolchain {}", self.executable.display());
        let mut package_builder = pkg::ToolchainPackageBuilder::new();
        package_builder.add_common()?;
        package_builder.add_executable_and_deps(self.executable.clone())?;

        // Helper to use -print-file-name and -print-prog-name to look up
        // files by path.
        let named_file = |kind: &str, name: &str| -> Option<PathBuf> {
            let mut output = process::Command::new(&self.executable)
                .arg(format!("-print-{}-name={}", kind, name))
                .output()
                .ok()?;
            debug!(
                "find named {} {} output:\n{}\n===\n{}",
                kind,
                name,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            if !output.status.success() {
                debug!("exit failure");
                return None;
            }

            // Remove the trailing newline (if present)
            if output.stdout.last() == Some(&b'\n') {
                output.stdout.pop();
            }

            // Create our PathBuf from the raw bytes.  Assume that relative
            // paths can be found via PATH.
            let path: PathBuf = OsString::from_vec(output.stdout).into();
            if path.is_absolute() {
                Some(path)
            } else {
                which::which(path).ok()
            }
        };

        // Helper to add a named file/program by to the package.
        // We ignore the case where the file doesn't exist, as we don't need it.
        let add_named_prog =
            |builder: &mut pkg::ToolchainPackageBuilder, name: &str| -> Result<()> {
                if let Some(path) = named_file("prog", name) {
                    builder.add_executable_and_deps(path)?;
                }
                Ok(())
            };
        let add_named_file =
            |builder: &mut pkg::ToolchainPackageBuilder, name: &str| -> Result<()> {
                if let Some(path) = named_file("file", name) {
                    builder.add_file(path)?;
                }
                Ok(())
            };

        // Add basic |as| and |objcopy| programs.
        add_named_prog(&mut package_builder, "as")?;
        add_named_prog(&mut package_builder, "objcopy")?;

        // Linker configuration.
        if Path::new("/etc/ld.so.conf").is_file() {
            package_builder.add_file("/etc/ld.so.conf".into())?;
        }
        let ld_conf_dir = Path::new("/etc/ld.so.conf.d");
        if ld_conf_dir.is_dir() {
            package_builder.add_dir_contents(ld_conf_dir)?;
        }

        // Compiler-specific handling
        match self.kind {
            CCompilerKind::Clang => {
                // Clang uses internal header files, so add them.
                if let Some(limits_h) = named_file("file", "include/limits.h") {
                    info!("limits_h = {}", limits_h.display());
                    package_builder.add_dir_contents(limits_h.parent().unwrap())?;
                }
            }

            CCompilerKind::Gcc => {
                // Various external programs / files which may be needed by gcc
                add_named_prog(&mut package_builder, "cc1")?;
                add_named_prog(&mut package_builder, "cc1plus")?;
                add_named_file(&mut package_builder, "specs")?;
                add_named_file(&mut package_builder, "liblto_plugin.so")?;
            }

            CCompilerKind::Cicc
            | CCompilerKind::CudaFE
            | CCompilerKind::Ptxas
            | CCompilerKind::Nvcc => {}

            CCompilerKind::Nvhpc => {
                // Various programs called by the nvc nvc++ front end.
                add_named_file(&mut package_builder, "cpp1")?;
                add_named_file(&mut package_builder, "cpp2")?;
                add_named_file(&mut package_builder, "opt")?;
                add_named_prog(&mut package_builder, "llc")?;
                add_named_prog(&mut package_builder, "acclnk")?;
            }

            _ => unreachable!(),
        }

        // Bundle into a compressed tarfile.
        package_builder.into_compressed_tar(f)
    }
}

/// The file name of `input` to put in the hash key, if any.
///
/// The inputs of nvcc's device-code steps are its own temporaries, named after
/// the source, and identical device code from different sources is meant to be
/// shared.
/// The target that the dependency file names for a compilation with
/// `dependency_args`: the last `-MT` value as written, or the last `-MQ` value
/// quoted for make. When a `-MD`-style flag has no target, the argument parser
/// adds `-MT` with the output path, so the target is there too.
fn dependency_target(dependency_args: &[OsString]) -> Option<Vec<u8>> {
    let mut target = None;
    let mut args = dependency_args.iter();
    while let Some(arg) = args.next() {
        let quoted = match arg.to_str() {
            Some("-MT") => false,
            Some("-MQ") => true,
            _ => continue,
        };
        let Some(value) = args.next() else {
            break;
        };
        let mut bytes = vec![];
        encode_path(&mut bytes, Path::new(value)).ok()?;
        target = Some(if quoted { make_quoted(&bytes) } else { bytes });
    }
    target
}

/// `target` quoted for make as GCC and Clang quote a `-MQ` value: `$` becomes
/// `$$`, `#` becomes `\#`, and a space or a tab gets a backslash, with each
/// backslash right before it doubled.
fn make_quoted(target: &[u8]) -> Vec<u8> {
    let mut quoted = Vec::with_capacity(target.len());
    for (i, &b) in target.iter().enumerate() {
        match b {
            b' ' | b'\t' => {
                let backslashes = target[..i].iter().rev().take_while(|&&c| c == b'\\');
                quoted.extend(std::iter::repeat_n(b'\\', backslashes.count() + 1));
            }
            b'$' => quoted.push(b'$'),
            b'#' => quoted.push(b'\\'),
            _ => {}
        }
        quoted.push(b);
    }
    quoted
}

fn hashed_input_file_name(language: Language, input: &Path) -> Option<&OsStr> {
    match language {
        Language::CudaFE | Language::Ptx | Language::Cubin => None,
        _ => input.file_name(),
    }
}

/// The cache is versioned by the inputs to `HashKeyParams::compute`.
pub const CACHE_VERSION: &[u8] = b"15";

/// True when a basedir is left in the preprocessed text, in a line that is not a line marker
/// or a `#pragma` line.
///
/// The compiler applies `-ffile-prefix-map` to `__FILE__`, but not to a path in a string from
/// `-D` or from a generated header. `strip_basedirs` removes such a path from the key, so another
/// folder would get an object that names this folder. A match counts by the same boundary rule
/// as `strip_basedirs` (start, ASCII whitespace, `"` or `<` before it). Line markers (`# 12` and
/// `#line`) and `#pragma` lines are not data of the program, so a match there does not count.
/// Other `#` lines count: the compiler puts the text of `#ident` into the object.
fn holds_basedir(preprocessor_output: &[u8], basedirs: &[Vec<u8>]) -> bool {
    basedirs.iter().any(|basedir| {
        memchr::memmem::find_iter(preprocessor_output, basedir).any(|pos| {
            let boundary = pos == 0
                || preprocessor_output[pos - 1].is_ascii_whitespace()
                || matches!(preprocessor_output[pos - 1], b'"' | b'<');
            let line_start =
                memchr::memrchr(b'\n', &preprocessor_output[..pos]).map_or(0, |n| n + 1);
            boundary && !is_marker_or_pragma(&preprocessor_output[line_start..pos])
        })
    })
}

/// True when the line that starts with `line` is a line marker or a `#pragma` line.
fn is_marker_or_pragma(line: &[u8]) -> bool {
    let line = line.trim_ascii_start();
    let Some(directive) = line.strip_prefix(b"#") else {
        return false;
    };
    let directive = directive.trim_ascii_start();
    directive.first().is_some_and(u8::is_ascii_digit)
        || directive.starts_with(b"line")
        || directive.starts_with(b"pragma")
}

/// Feed the compiler arguments into `m`, with the base directories stripped.
///
/// The arguments are hashed verbatim, so any that spell out an absolute path -
/// `-ffile-prefix-map=/home/user/project=.` above all - would tie the cache
/// entry to one checkout of the tree. See [`strip_basedirs_from_arg`].
pub fn hash_arguments(m: &mut Digest, arguments: &[OsString], basedirs: &[Vec<u8>]) {
    hash_key_arguments(m, arguments, basedirs, false);
}

/// [`hash_arguments`], but with `defines_as_written` the define arguments (`-D`, `-U` and their
/// long spellings, see [`path_defines::define_body`]), the `-Wp` arguments and the value of
/// `-Xpreprocessor` keep their basedirs.
fn hash_key_arguments(
    m: &mut Digest,
    arguments: &[OsString],
    basedirs: &[Vec<u8>],
    defines_as_written: bool,
) {
    let mut after_xpreprocessor = false;
    for arg in arguments {
        let bytes = arg.as_encoded_bytes();
        let as_written = defines_as_written
            && (after_xpreprocessor
                || path_defines::define_body(bytes).is_some()
                || bytes.starts_with(b"-Wp"));
        after_xpreprocessor = bytes == b"-Xpreprocessor";
        // Same shape as OsString's own Hash impl: the bytes, then a separator
        // that cannot occur in them.
        if as_written {
            m.update(bytes);
        } else {
            m.update(&strip_basedirs_from_arg(bytes, basedirs));
        }
        m.update(&[0xff]);
    }
}

/// Parameters for computing a hash key for C/C++ compilation caching.
///
/// Construct with required fields via [`HashKeyParams::new`], then add optional
/// fields with builder methods.
///
/// # Example
/// ```ignore
/// let hash = HashKeyParams::new(
///     "abc123",          // compiler_digest
///     Language::C,        // language
///     &args,             // arguments
///     output             // preprocessor_output
/// )
/// .with_extra_hashes(&extra)
/// .with_plusplus(true)
/// .compute();
/// ```
#[derive(Debug, Clone)]
pub struct HashKeyParams<'a> {
    compiler_digest: &'a str,
    language: Language,
    arguments: &'a [OsString],
    extra_hashes: &'a [String],
    env_vars: &'a [(OsString, OsString)],
    preprocessor_output: &'a [u8],
    plusplus: bool,
    basedirs: &'a [Vec<u8>],
    assembler_digest: Option<&'a str>,
    input_file_name: Option<&'a OsStr>,
    defines_as_written: bool,
}

impl<'a> HashKeyParams<'a> {
    /// Creates a new hash key parameter set with required fields.
    ///
    /// Optional fields have default values and can be set via `with_*` methods.
    ///
    /// # Arguments
    /// * `compiler_digest` - Hash of the compiler executable
    /// * `language` - Source language being compiled
    /// * `arguments` - Compiler arguments
    /// * `preprocessor_output` - Preprocessed source to hash
    pub fn new(
        compiler_digest: &'a str,
        language: Language,
        arguments: &'a [OsString],
        preprocessor_output: &'a [u8],
    ) -> Self {
        Self {
            compiler_digest,
            language,
            arguments,
            preprocessor_output,
            extra_hashes: &[],
            env_vars: &[],
            plusplus: false,
            basedirs: &[],
            assembler_digest: None,
            input_file_name: None,
            defines_as_written: false,
        }
    }

    /// Sets additional hash data to include in the cache key.
    pub fn with_extra_hashes(mut self, extra_hashes: &'a [String]) -> Self {
        self.extra_hashes = extra_hashes;
        self
    }

    /// Sets the environment variables to consider for caching.
    pub fn with_env_vars(mut self, env_vars: &'a [(OsString, OsString)]) -> Self {
        self.env_vars = env_vars;
        self
    }

    /// Sets whether this is a C++ compiler (affects clang/clang++ distinction).
    pub fn with_plusplus(mut self, plusplus: bool) -> Self {
        self.plusplus = plusplus;
        self
    }

    /// Sets the base directories for path normalization.
    pub fn with_basedirs(mut self, basedirs: &'a [Vec<u8>]) -> Self {
        self.basedirs = basedirs;
        self
    }

    /// Sets the identity of the assembler the compiler will run, if any.
    pub fn with_assembler_digest(mut self, assembler_digest: Option<&'a str>) -> Self {
        self.assembler_digest = assembler_digest;
        self
    }

    /// Hash the `-D` and `-U` arguments with no basedir stripped (rule K is off for a reason in
    /// [`path_defines`](super::path_defines)).
    pub fn with_defines_as_written(mut self, defines_as_written: bool) -> Self {
        self.defines_as_written = defines_as_written;
        self
    }

    /// Sets the file name, without its directory, of the source being compiled.
    pub fn with_input_file_name(mut self, input_file_name: Option<&'a OsStr>) -> Self {
        self.input_file_name = input_file_name;
        self
    }

    /// Computes the hash key based on the configured parameters.
    ///
    /// If `basedirs` are provided, paths in the preprocessor output will be normalized by
    /// stripping the longest matching basedir prefix. This enables cache hits across different
    /// absolute paths (similar to ccache's CCACHE_BASEDIR).
    ///
    /// # Note
    /// If you change any of the inputs to the hash, you should change `CACHE_VERSION`.
    pub fn compute(&self) -> String {
        let mut m = Digest::new();
        m.update(self.compiler_digest.as_bytes());
        // clang and clang++ have different behavior despite being byte-for-byte identical binaries, so
        // we have to incorporate that into the hash as well.
        m.update(&[self.plusplus as u8]);
        m.update(CACHE_VERSION);
        m.update(self.language.as_str().as_bytes());
        hash_key_arguments(
            &mut m,
            self.arguments,
            self.basedirs,
            self.defines_as_written,
        );
        for hash in self.extra_hashes {
            m.update(hash.as_bytes());
        }
        if let Some(assembler_digest) = self.assembler_digest {
            m.update(assembler_digest.as_bytes());
        }
        // The compiler writes the source's file name into the object (the
        // STT_FILE symbol on ELF), and -P leaves it out of the preprocessed
        // output, so two sources that preprocess the same would share an
        // object naming only one of them. The directory is left out: the
        // symbol does not record it, and keeping it would cost cache hits
        // across checkouts.
        if let Some(input_file_name) = self.input_file_name {
            input_file_name.hash(&mut HashToDigest { digest: &mut m });
        }

        for (var, val) in self.env_vars.iter() {
            if in_key_env(var) {
                var.hash(&mut HashToDigest { digest: &mut m });
                m.update(&b"="[..]);
                val.hash(&mut HashToDigest { digest: &mut m });
            }
        }

        // Strip basedirs from preprocessor output if configured
        let preprocessor_output_to_hash = strip_basedirs(self.preprocessor_output, self.basedirs);

        m.update(&preprocessor_output_to_hash);
        m.finish()
    }
}

#[cfg(test)]
mod test {
    use std::{collections::VecDeque, sync::Mutex};

    use super::*;

    /// A storage keeps a new direct-mode entry back until each result that it names is
    /// stored, so the entry must name its results.
    #[test]
    fn result_keys_names_each_result() {
        let mut entry = PreprocessorCacheEntry::new();
        assert_eq!(entry.result_keys().count(), 0);
        let files: [(String, std::path::PathBuf); 0] = [];
        entry.add_result("result-key", files, &[], &[], None);
        assert_eq!(entry.result_keys().collect::<Vec<_>>(), ["result-key"]);
    }

    /// The target of the dependency file: the last `-MT` value as written, or the last
    /// `-MQ` value quoted for make as GCC and Clang quote it.
    #[test]
    fn the_dependency_target_is_the_last_target_flag() {
        let target = |args: Vec<OsString>| dependency_target(&args).map(String::from_utf8);
        assert_eq!(target(ovec!["-MD", "-MF", "a.d"]), None);
        let written = ovec!["-MD", "-MF", "a.d", "-MT", "q$x.o"];
        assert_eq!(target(written), Some(Ok("q$x.o".to_owned())));
        let last = ovec!["-MQ", "first.o", "-MD", "-MT", "out/a.o"];
        assert_eq!(target(last), Some(Ok("out/a.o".to_owned())));
        let quoted = ovec!["-MMD", "-MQ", "q$x #1 a\\ b.o"];
        assert_eq!(
            target(quoted),
            Some(Ok("q$$x\\ \\#1\\ a\\\\\\ b.o".to_owned()))
        );
    }

    #[test]
    fn test_same_content() {
        let args = ovec!["a", "b", "c"];
        let h1 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();
        let h2 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_plusplus_differs() {
        let args = ovec!["a", "b", "c"];
        let h1 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();
        let h2 = HashKeyParams::new("abcd", Language::C, &args, b"hello world")
            .with_plusplus(true)
            .compute();
        assert_neq!(h1, h2);
    }

    #[test]
    fn test_assembler_digest_differs() {
        let args = ovec!["a", "b", "c"];
        let h1 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();
        let h2 = HashKeyParams::new("abcd", Language::C, &args, b"hello world")
            .with_assembler_digest(Some("abcd"))
            .compute();
        let h3 = HashKeyParams::new("abcd", Language::C, &args, b"hello world")
            .with_assembler_digest(Some("efgh"))
            .compute();
        assert_neq!(h1, h2);
        assert_neq!(h2, h3);
        // Not knowing the assembler must keep the key the compiler alone would give,
        // so that caches predating assembler tracking stay usable.
        let h4 = HashKeyParams::new("abcd", Language::C, &args, b"hello world")
            .with_assembler_digest(None)
            .compute();
        assert_eq!(h1, h4);
    }

    #[test]
    fn test_input_file_name_differs() {
        let args = ovec!["a", "b", "c"];
        let hash_for = |input: &str| {
            HashKeyParams::new("abcd", Language::C, &args, b"")
                .with_input_file_name(Path::new(input).file_name())
                .compute()
        };
        assert_neq!(hash_for("alpha.c"), hash_for("beta.c"));
        assert_eq!(hash_for("alpha.c"), hash_for("src/alpha.c"));
        assert_eq!(hash_for("/a/alpha.c"), hash_for("/b/alpha.c"));
    }

    #[test]
    fn test_device_code_input_file_name_ignored() {
        let args = ovec!["a", "b", "c"];
        let hash_for = |language: Language, input: &str| {
            HashKeyParams::new("abcd", language, &args, b"device code")
                .with_input_file_name(hashed_input_file_name(language, Path::new(input)))
                .compute()
        };
        // nvcc names the inputs of its device-code steps after the source, so
        // two sources with the same device code must still share these entries.
        assert_eq!(
            hash_for(Language::CudaFE, "alpha.cpp1.ii"),
            hash_for(Language::CudaFE, "beta.cpp1.ii")
        );
        assert_eq!(
            hash_for(Language::Ptx, "alpha.cpp1.ii"),
            hash_for(Language::Ptx, "beta.cpp1.ii")
        );
        assert_eq!(
            hash_for(Language::Cubin, "alpha.ptx"),
            hash_for(Language::Cubin, "beta.ptx")
        );
        // Everything else keeps the file name in the key.
        assert_neq!(
            hash_for(Language::C, "alpha.c"),
            hash_for(Language::C, "beta.c")
        );
        assert_neq!(
            hash_for(Language::Cuda, "alpha.cu"),
            hash_for(Language::Cuda, "beta.cu")
        );
    }

    #[test]
    fn test_header_differs() {
        let args = ovec!["a", "b", "c"];
        let h1 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();
        let h2 = HashKeyParams::new("abcd", Language::CHeader, &args, b"hello world").compute();
        assert_neq!(h1, h2);
    }

    #[test]
    fn test_plusplus_header_differs() {
        let args = ovec!["a", "b", "c"];
        let h1 = HashKeyParams::new("abcd", Language::Cxx, &args, b"hello world")
            .with_plusplus(true)
            .compute();
        let h2 = HashKeyParams::new("abcd", Language::CxxHeader, &args, b"hello world")
            .with_plusplus(true)
            .compute();
        assert_neq!(h1, h2);
    }

    #[test]
    fn test_hash_key_executable_contents_differs() {
        let args = ovec!["a", "b", "c"];
        let h1 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();
        let h2 = HashKeyParams::new("wxyz", Language::C, &args, b"hello world").compute();
        assert_neq!(h1, h2);
    }

    #[test]
    fn test_hash_key_args_differs() {
        let abc = ovec!["a", "b", "c"];
        let xyz = ovec!["x", "y", "z"];
        let ab = ovec!["a", "b"];
        let a = ovec!["a"];

        let h_abc = HashKeyParams::new("abcd", Language::C, &abc, b"hello world").compute();
        let h_xyz = HashKeyParams::new("abcd", Language::C, &xyz, b"hello world").compute();
        let h_ab = HashKeyParams::new("abcd", Language::C, &ab, b"hello world").compute();
        let h_a = HashKeyParams::new("abcd", Language::C, &a, b"hello world").compute();

        assert_neq!(h_abc, h_xyz);
        assert_neq!(h_abc, h_ab);
        assert_neq!(h_abc, h_a);
    }

    #[test]
    fn test_hash_key_preprocessed_content_differs() {
        let args = ovec!["a", "b", "c"];
        let h1 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();
        let h2 = HashKeyParams::new("abcd", Language::C, &args, b"goodbye").compute();
        assert_neq!(h1, h2);
    }

    #[test]
    fn test_hash_key_env_var_differs() {
        let args = ovec!["a", "b", "c"];
        for var in crate::compiler::preprocessor_cache::KEY_ENV_VARS {
            let h1 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();

            let vars1 = vec![(OsString::from(var), OsString::from("something"))];
            let h2 = HashKeyParams::new("abcd", Language::C, &args, b"hello world")
                .with_env_vars(&vars1)
                .compute();

            let vars2 = vec![(OsString::from(var), OsString::from("something else"))];
            let h3 = HashKeyParams::new("abcd", Language::C, &args, b"hello world")
                .with_env_vars(&vars2)
                .compute();

            assert_neq!(h1, h2);
            assert_neq!(h2, h3);
        }
    }

    #[test]
    fn test_extra_hash_data() {
        let args = ovec!["a", "b", "c"];
        let extra_data = stringvec!["hello", "world"];

        let h1 = HashKeyParams::new("abcd", Language::C, &args, b"hello world")
            .with_extra_hashes(&extra_data)
            .compute();
        let h2 = HashKeyParams::new("abcd", Language::C, &args, b"hello world").compute();

        assert_neq!(h1, h2);
    }

    #[test]
    fn defines_as_written_keep_the_basedir_of_a_bare_define() {
        let key = |root: &str, as_written: bool| {
            let args = vec![
                OsString::from(format!("-DX={root}/a")),
                OsString::from("-c"),
            ];
            let basedirs = [format!("{root}/").into_bytes()];
            HashKeyParams::new("abcd", Language::C, &args, b"int a;")
                .with_basedirs(&basedirs)
                .with_defines_as_written(as_written)
                .compute()
        };
        // As before: the basedir after `=` is stripped.
        assert_eq!(key("/one", false), key("/two", false));
        assert_neq!(key("/one", true), key("/two", true));
    }

    #[test]
    fn defines_as_written_keep_the_basedir_of_each_define_spelling() {
        for spelling in [
            &["--define-macro=X={root}/a"][..],
            &["--undefine-macro={root}"],
            &["-Xclang", "-DX={root}/a"],
        ] {
            let key = |root: &str, as_written: bool| {
                let mut args: Vec<OsString> = spelling
                    .iter()
                    .map(|a| OsString::from(a.replace("{root}", root)))
                    .collect();
                args.push(OsString::from("-c"));
                let basedirs = [format!("{root}/").into_bytes()];
                HashKeyParams::new("abcd", Language::C, &args, b"int a;")
                    .with_basedirs(&basedirs)
                    .with_defines_as_written(as_written)
                    .compute()
            };
            assert_eq!(key("/one", false), key("/two", false), "{spelling:?}");
            assert_ne!(key("/one", true), key("/two", true), "{spelling:?}");
        }
    }

    /// Keys of fixed inputs, as the fork gave them with rule K. They must not change, so that
    /// entries in the cache stay valid.
    #[test]
    fn keys_of_fixed_inputs_do_not_change() {
        let basedirs = [b"/root/p/".to_vec()];
        let with_define = ovec![
            "-c",
            "-DX=\"/root/p/a\"",
            "-DY=/root/p/b",
            "-ffile-prefix-map=/root/p=.",
            "-g"
        ];
        let plain = ovec!["-c", "-O2"];
        let keys = [
            HashKeyParams::new("abcd", Language::C, &with_define, b"int x;")
                .with_basedirs(&basedirs)
                .compute(),
            HashKeyParams::new("abcd", Language::C, &with_define, b"int x;")
                .with_basedirs(&basedirs)
                .with_defines_as_written(true)
                .compute(),
            HashKeyParams::new("abcd", Language::Cxx, &plain, b"int y;")
                .with_plusplus(true)
                .compute(),
        ];
        assert_eq!(
            keys,
            [
                "cd7b0b332aee07f51215b2cd30e694816833d7889b5597579e2ece0c5f50713d",
                "4804b999a56edbb4a7ea8210c2139b93f5858bdc93fa5a3bc78cb2371741c93d",
                "036f80258e3da33235a063580a4a6579f4798de5459e5e677a4895060ea09dd8",
            ]
        );
    }

    #[test]
    fn holds_basedir_finds_a_path_in_a_string() {
        let basedirs = [b"/root/".to_vec()];
        let text = b"const char *d(void) { return \"/root/data\"; }\n";
        assert!(holds_basedir(text, &basedirs));
        assert!(holds_basedir(b"/root/a", &basedirs));
        assert!(holds_basedir(b"int a;\nx = </root/a>;", &basedirs));
        // The compiler puts the text of `#ident` into the object.
        assert!(holds_basedir(b"int a;\n#ident \"/root/a\"\n", &basedirs));
        assert!(holds_basedir(b"# define D \"/root/a\"\n", &basedirs));
    }

    #[test]
    fn holds_basedir_ignores_mapped_paths_hash_lines_and_other_folders() {
        let basedirs = [b"/root/".to_vec()];
        let none = |text: &[u8]| assert!(!holds_basedir(text, &basedirs), "{text:?}");
        none(b"const char *w(void) { return \"./src/w.c\"; }\n");
        none(b"# 1 \"/root/src/w.c\"\nint a;\n");
        none(b"int a;\n#pragma clang module import \"/root/m\"\n");
        none(b"int a;\n  \t# 2 \"/root/src/w.h\" 1\n");
        none(b"#line 3 \"/root/src/w.h\"\nint a;\n");
        none(b"# pragma once \"/root/m\"\n");
        none(b"x = \"/rootx/a\";\n");
        none(b"x = \"a/root/b\";\n");
        assert!(!holds_basedir(b"\"/root/a\"", &[]));
    }

    #[test]
    fn test_hash_key_basedirs() {
        let args = ovec!["a", "b", "c"];
        let preprocessed1 = b"# 1 \"/home/user1/project/src/main.c\"\nint main() { return 0; }";
        let preprocessed2 = b"# 1 \"/home/user2/project/src/main.c\"\nint main() { return 0; }";
        let basedirs = [
            b"/home/user1/project".to_vec(),
            b"/home/user2/project".to_vec(),
        ];

        // Helper to compute with basedirs
        let hash_with_basedirs = |output: &[u8], dirs: &[Vec<u8>]| {
            HashKeyParams::new("abcd", Language::C, &args, output)
                .with_basedirs(dirs)
                .compute()
        };

        // Test 1: Same hash with different absolute paths when basedir is used
        let h1 = hash_with_basedirs(preprocessed1, &basedirs);
        let h2 = hash_with_basedirs(preprocessed2, &basedirs);
        assert_eq!(h1, h2);

        // Test 2: Same hash with single basedir that matches each
        assert_eq!(
            hash_with_basedirs(preprocessed1, &basedirs[..1]),
            hash_with_basedirs(preprocessed2, &basedirs[1..])
        );

        // Test 3: Different hashes without basedir
        assert_neq!(
            HashKeyParams::new("abcd", Language::C, &args, preprocessed1).compute(),
            HashKeyParams::new("abcd", Language::C, &args, preprocessed2).compute()
        );

        // Test 4: Works for C++ files too
        let preprocessed_cpp1 =
            b"# 1 \"/home/user1/project/src/main.cpp\"\nint main() { return 0; }";
        let preprocessed_cpp2 =
            b"# 1 \"/home/user2/project/src/main.cpp\"\nint main() { return 0; }";
        let h_cpp1 = HashKeyParams::new("abcd", Language::Cxx, &args, preprocessed_cpp1)
            .with_plusplus(true)
            .with_basedirs(&basedirs)
            .compute();
        let h_cpp2 = HashKeyParams::new("abcd", Language::Cxx, &args, preprocessed_cpp2)
            .with_plusplus(true)
            .with_basedirs(&basedirs)
            .compute();
        assert_eq!(h_cpp1, h_cpp2);

        // Test 5: Doesn't work with trailing slash in basedir, they must be normalized in config
        let basedir_slash = b"/home/user1/project/".to_vec();
        let h_slash = hash_with_basedirs(preprocessed1, std::slice::from_ref(&basedir_slash));
        assert_neq!(h1, h_slash);

        // Test 6: Multiple basedirs - longest match wins
        let multi_basedirs = vec![
            b"/home/user1".to_vec(),
            b"/home/user1/project".to_vec(), // This should match (longest)
        ];
        assert_eq!(h1, hash_with_basedirs(preprocessed1, &multi_basedirs));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn test_hash_key_basedirs_windows_escaped_backslashes() {
        // On Windows, paths in preprocessor output are C string literals with
        // escaped backslashes (e.g. MSVC: #line 1 "D:\\dir\\file.c", clang:
        // # 1 "D:\\dir\\file.c"). The same source compiled from two different
        // directories must produce the same hash when both are basedirs.
        let args = ovec!["a", "b", "c"];
        let preprocessed1 =
            b"#line 1 \"D:\\\\dev\\\\user1\\\\project\\\\src\\\\main.c\"\nint main() { return 0; }";
        let preprocessed2 =
            b"#line 1 \"E:\\\\work\\\\user2\\\\checkout\\\\src\\\\main.c\"\nint main() { return 0; }";
        // As normalized by Config: lowercase, forward slashes, trailing slash
        let basedirs = [
            b"d:/dev/user1/project/".to_vec(),
            b"e:/work/user2/checkout/".to_vec(),
        ];

        let hash_with_basedirs = |output: &[u8], dirs: &[Vec<u8>]| {
            HashKeyParams::new("abcd", Language::C, &args, output)
                .with_basedirs(dirs)
                .compute()
        };

        // Same hash with different absolute (escaped backslash) paths
        let h1 = hash_with_basedirs(preprocessed1, &basedirs);
        let h2 = hash_with_basedirs(preprocessed2, &basedirs);
        assert_eq!(h1, h2);

        // Different hashes without basedirs
        assert_neq!(
            HashKeyParams::new("abcd", Language::C, &args, preprocessed1).compute(),
            HashKeyParams::new("abcd", Language::C, &args, preprocessed2).compute()
        );
    }

    #[test]
    fn test_language_from_file_name() {
        fn t(extension: &str, expected: Language) {
            let path_str = format!("input.{}", extension);
            let path = Path::new(&path_str);
            let actual = Language::from_file_name(path);
            assert_eq!(actual, Some(expected));
        }

        t("s", Language::Assembler);
        t("S", Language::AssemblerToPreprocess);
        t("sx", Language::AssemblerToPreprocess);

        t("c", Language::C);

        t("i", Language::CPreprocessed);

        t("C", Language::Cxx);
        t("cc", Language::Cxx);
        t("cp", Language::Cxx);
        t("cpp", Language::Cxx);
        t("CPP", Language::Cxx);
        t("cxx", Language::Cxx);
        t("c++", Language::Cxx);

        t("ii", Language::CxxPreprocessed);

        t("h", Language::GenericHeader);

        t("hh", Language::CxxHeader);
        t("H", Language::CxxHeader);
        t("hp", Language::CxxHeader);
        t("hxx", Language::CxxHeader);
        t("hpp", Language::CxxHeader);
        t("HPP", Language::CxxHeader);
        t("h++", Language::CxxHeader);
        t("tcc", Language::CxxHeader);

        t("m", Language::ObjectiveC);

        t("mi", Language::ObjectiveCPreprocessed);

        t("M", Language::ObjectiveCxx);
        t("mm", Language::ObjectiveCxx);

        t("mii", Language::ObjectiveCxxPreprocessed);

        t("cu", Language::Cuda);
        t("hip", Language::Hip);
    }

    #[test]
    fn test_language_from_file_name_none() {
        fn t(extension: &str) {
            let path_str = format!("input.{}", extension);
            let path = Path::new(&path_str);
            let actual = Language::from_file_name(path);
            let expected = None;
            assert_eq!(actual, expected);
        }

        // gcc parses file-extensions as case-sensitive
        t("Cp");
        t("Cpp");
        t("Hp");
        t("Hpp");
        t("Mm");
        t("Cu");
    }

    /// An include whose text refuses direct mode (system headers too) gives no entry, with its
    /// rule. Only the time rule follows `ignore_time_macros`.
    #[test]
    fn an_include_whose_text_refuses_direct_mode_writes_no_entry() {
        let dir = tempfile::tempdir().unwrap();
        let header = dir.path().join("h.h");
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
        let remember = |config, system| {
            let mut included_files = HashMap::new();
            let kept = remember_include_file(
                header.to_str().unwrap().as_bytes(),
                Path::new("input.c"),
                dir.path(),
                &mut included_files,
                &mut Vec::new(),
                &mut Digest::new(),
                system,
                config,
                later,
                &StandardFsAbstraction,
            )
            .unwrap();
            (kept, included_files.len())
        };
        let config = PreprocessorCacheModeConfig::activated();
        for (text, rule) in [
            (
                "static const char *d = __DATE__;\n",
                direct_rules::TIME_MACRO,
            ),
            (
                "static const char *s = __TIMESTAMP__;\n",
                direct_rules::TIME_MACRO,
            ),
            (
                "static const char *t = __TIME__;\n",
                direct_rules::TIME_MACRO,
            ),
            (
                "const char e[] = {\n#embed \"d.bin\"\n};\n",
                direct_rules::EMBED,
            ),
            ("#if __has_embed(<d.bin>)\n#endif\n", direct_rules::EMBED),
            (
                "#define H <o.h>\n#if __has_include(H)\n#endif\n",
                direct_rules::PROBE,
            ),
        ] {
            std::fs::write(&header, text).unwrap();
            for system in [false, true] {
                assert_eq!(remember(config, system), (Err(rule), 0), "{text:?}");
            }
        }

        std::fs::write(&header, "/// a single #embed directive.\n#define A 1\n").unwrap();
        assert_eq!(remember(config, true), (Ok(()), 1));

        let ignore = PreprocessorCacheModeConfig {
            ignore_time_macros: true,
            ..config
        };
        std::fs::write(&header, "static const char *d = __DATE__;\n").unwrap();
        assert_eq!(remember(ignore, false), (Ok(()), 1));
        std::fs::write(&header, "#embed \"d.bin\"\n").unwrap();
        assert_eq!(remember(ignore, false), (Err(direct_rules::EMBED), 0));
    }

    /// `.incbin` with a tab, two blanks or an escaped quote, and `.include`, in the preprocessed
    /// text: no entry.
    #[test]
    fn the_assembler_rule_refuses_the_entry() {
        for text in [
            "__asm__(\".incbin\t\\\"b.bin\\\"\");\n",
            "__asm__(\".incbin\\t\\\"b.bin\\\"\");\n",
            ".incbin  \"b.bin\"\n",
            ".include \"x.s\"\n",
        ] {
            let mut bytes = text.as_bytes().to_vec();
            let kept = process_preprocessed_file(
                Path::new("/work/x.c"),
                Path::new("/work"),
                &mut bytes,
                &mut HashMap::new(),
                PreprocessorCacheModeConfig::activated(),
                std::time::SystemTime::now(),
                StandardFsAbstraction,
                &mut Markers::default(),
            )
            .unwrap();
            assert_eq!(kept, Err(direct_rules::INCBIN), "{text:?}");
        }
    }

    #[test]
    fn a_timestamp_header_is_not_remembered() {
        let dir = tempfile::tempdir().unwrap();
        let header = dir.path().join("timestamp.h");
        std::fs::write(&header, b"static const char *t = __TIMESTAMP__;\n").unwrap();
        let meta = PreprocessorFileMetadata {
            is_dir: false,
            is_file: true,
            modified: None,
            ctime_or_creation: None,
        };
        let fs_impl = TestFs {
            metadata_results: Mutex::new([(header.clone(), meta)].into_iter().collect()),
            open_results: Mutex::new(
                [(
                    header.clone(),
                    Box::new(&b"static const char *t = __TIMESTAMP__;\n"[..])
                        as Box<dyn std::io::Read>,
                )]
                .into_iter()
                .collect(),
            ),
        };
        let mut included_files = HashMap::new();
        assert_eq!(
            remember_include_file(
                header.to_str().unwrap().as_bytes(),
                Path::new("input.c"),
                dir.path(),
                &mut included_files,
                &mut Vec::new(),
                &mut Digest::new(),
                false,
                PreprocessorCacheModeConfig::activated(),
                std::time::SystemTime::now(),
                &fs_impl,
            )
            .unwrap(),
            Err(direct_rules::TIME_MACRO)
        );
        assert!(included_files.is_empty());
    }

    #[test]
    fn test_process_preprocessed_file() {
        env_logger::builder()
            .is_test(true)
            .filter_level(log::LevelFilter::Debug)
            .try_init()
            .ok();
        let input_file = Path::new("tests/test.c");
        let path = Path::new(file!())
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        // This should be portable since the only headers present in this
        // output are system headers, which aren't interacted with
        // on the filesystem if configured.
        let path = path.join("tests/test.c.gcc-13.2.0-preproc");
        let mut bytes = std::fs::read(path).unwrap();
        let original_bytes = bytes.clone();
        let mut include_files = HashMap::new();

        let config = PreprocessorCacheModeConfig {
            use_preprocessor_cache_mode: true,
            skip_system_headers: true,
            ..Default::default()
        };
        let success = process_preprocessed_file(
            input_file,
            Path::new(""),
            &mut bytes,
            &mut include_files,
            config,
            std::time::SystemTime::now(),
            StandardFsAbstraction,
            &mut Markers::default(),
        )
        .unwrap();
        assert_eq!(&bytes, &original_bytes);
        assert_eq!(success, Ok(()));
        assert_eq!(include_files.len(), 0);
    }

    /// A relative include path that leaves the working folder (`../src/h.h`, as a compile in a
    /// build folder writes it) names the file above that folder, not a file of the same name
    /// below it.
    #[test]
    fn an_include_above_the_working_folder_is_that_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let (build, src) = (dir.path().join("build"), dir.path().join("src"));
        std::fs::create_dir_all(build.join("src")).unwrap();
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("h.h"), "#define H 1\n").unwrap();
        std::fs::write(src.join("x.c"), "#include \"h.h\"\nint x = H;\n").unwrap();
        // Same name below the working folder, other text.
        std::fs::write(build.join("src/h.h"), "#define H 2\n").unwrap();
        std::fs::write(build.join("src/x.c"), "int x = 2;\n").unwrap();
        let mut bytes =
            b"# 1 \"../src/x.c\"\n# 1 \"../src/h.h\" 1\n# 2 \"../src/x.c\" 2\nint x = 1;\n"
                .to_vec();
        let mut include_files = HashMap::new();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let success = process_preprocessed_file(
            &build.join("../src/x.c"),
            &build,
            &mut bytes,
            &mut include_files,
            PreprocessorCacheModeConfig::activated(),
            later,
            StandardFsAbstraction,
            &mut Markers::default(),
        )
        .unwrap();
        let names: Vec<_> = include_files.keys().cloned().collect();
        assert_eq!(names, [src.join("h.h")], "the input is not an include");
        assert_eq!(success, Ok(()));
    }

    /// Process `text` as the preprocessed text of `x.c` in `cwd`, with every file older than
    /// the start of the compile. Returns the rule and the markers.
    fn process_text(cwd: &Path, text: &str) -> (Kept, Markers) {
        let mut bytes = text.as_bytes().to_vec();
        let mut markers = Markers::default();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let kept = process_preprocessed_file(
            &cwd.join("x.c"),
            cwd,
            &mut bytes,
            &mut HashMap::new(),
            PreprocessorCacheModeConfig::activated(),
            later,
            StandardFsAbstraction,
            &mut markers,
        )
        .unwrap();
        (kept, markers)
    }

    /// The lines of `-dI` leave the text (only their ends of line stay), so that the key and the
    /// basedir check do not see them, and each goes to the file that the compiler is in: a
    /// guarded include that the text has no marker of is in `markers.directives`.
    #[test]
    fn the_include_lines_of_dash_d_i_are_taken() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        std::fs::create_dir_all(cwd.join("inc")).unwrap();
        std::fs::write(cwd.join("x.c"), "#include \"a.h\"\n#include H\n").unwrap();
        std::fs::write(cwd.join("inc/a.h"), "#pragma once\n#define H \"a.h\"\n").unwrap();
        let text = "# 1 \"x.c\"\n#include \"a.h\" /* clang -E -dI */\n# 1 \"x.c\"\n\
                    # 1 \"inc/a.h\" 1\n# 3 \"x.c\" 2\n#include \"a.h\" /* clang -E -dI */\nint x;\n";
        let mut bytes = text.as_bytes().to_vec();
        let mut markers = Markers::default();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let kept = process_preprocessed_file(
            &cwd.join("x.c"),
            cwd,
            &mut bytes,
            &mut HashMap::new(),
            PreprocessorCacheModeConfig::activated(),
            later,
            StandardFsAbstraction,
            &mut markers,
        )
        .unwrap();
        assert_eq!(kept, Ok(()));
        assert!(!markers.unechoed);
        let left = String::from_utf8(bytes).unwrap();
        let wanted = "# 1 \"x.c\"\n\n# 1 \"x.c\"\n# 1 \"inc/a.h\" 1\n# 3 \"x.c\" 2\n\nint x;\n";
        assert_eq!(left, wanted);
        let taken = taken_digest(&markers.taken, &[]);
        assert!(taken.is_some());
        assert_eq!(take_text(text), (left.clone(), taken.clone()));
        // Another name in a line: the same text is left, another digest.
        let other = text.replacen("#include \"a.h\"", "#include \"b.h\"", 1);
        let (other_left, other_taken) = take_text(&other);
        assert_eq!(other_left, left);
        assert_ne!(other_taken, taken);
        let echoed: Vec<_> = (markers.directives.iter())
            .filter(|d| d.path == cwd.join("x.c"))
            .map(|d| String::from_utf8_lossy(&d.includes[0].name).into_owned())
            .collect();
        assert_eq!(echoed, ["a.h", "a.h"]);

        // The same text with no lines of `-dI`: an include ran with no trace.
        let (_, markers) = process_text(cwd, "# 1 \"x.c\"\n# 1 \"inc/a.h\" 1\n# 3 \"x.c\" 2\n");
        assert!(markers.unechoed);
    }

    /// The text that [`take_include_echoes`] leaves of `text`, and the digest of its lines with
    /// no basedir.
    fn take_text(text: &str) -> (String, Option<String>) {
        let mut bytes = text.as_bytes().to_vec();
        let (_, taken) = take_include_echoes(&mut bytes);
        (String::from_utf8(bytes).unwrap(), taken_digest(&taken, &[]))
    }

    /// Smoke-16: what the lines of `-dI` put in the key does not hold the folder of the project.
    /// In a copy at a longer path, the line markers before a line are longer (its byte offset
    /// moves, its line number does not), and the name of an include with a basedir in it (a
    /// unity source of CMake) is longer: the text that is left, with the basedirs taken out, and
    /// the digest of the lines are the same in both folders.
    #[test]
    fn the_taken_lines_do_not_hold_the_folder() {
        let text = |root: &str| {
            format!(
                "# 1 \"{root}/src/x.c\"\n# 1 \"<built-in>\" 1\n# 1 \"{root}/src/x.c\" 2\n\
                 #include <string.h> /* clang -E -dI */\n# 1 \"/usr/include/string.h\" 1 3\n\
                 int s;\n# 2 \"{root}/src/x.c\" 2\n\
                 #include \"{root}/src/a.c\" /* clang -E -dI */\n# 1 \"{root}/src/a.c\" 1\n\
                 int a;\n# 3 \"{root}/src/x.c\" 2\n"
            )
        };
        let key = |root: &str| {
            let mut bytes = text(root).into_bytes();
            let (_, taken) = take_include_echoes(&mut bytes);
            assert_eq!(taken.len(), 2, "{root}");
            // The marker spells the file of `<string.h>` by the folder it was found in, and the
            // file of the absolute name as the line does.
            assert!(!taken[0].entered && taken[1].entered, "{taken:?}");
            let basedirs = [format!("{root}/").into_bytes()];
            let left = strip_basedirs(&bytes, &basedirs).into_owned();
            (left, taken_digest(&taken, &basedirs))
        };
        let one = key("/work/one");
        assert!(one.1.is_some());
        assert_eq!(key("/work/second-copy"), one);
        // With no basedir, the folder is in the key (the key keeps the folders then).
        let (_, raw) = take_text(&text("/work/one"));
        assert_ne!(take_text(&text("/work/two")).1, raw);
    }

    /// A line of `-dI` is entered when the next line that is not blank (nor a marker that only
    /// sets the line) is the marker that enters the file it names. A line of a raw string that
    /// looks like one is not: no marker, the marker of another file, or a marker with no flag 1
    /// after it.
    #[test]
    fn a_taken_line_is_entered_only_when_the_marker_of_its_file_follows() {
        let entered = |text: &str| {
            let mut bytes = text.as_bytes().to_vec();
            let (_, taken) = take_include_echoes(&mut bytes);
            assert_eq!(taken.len(), 1, "{text:?}");
            taken[0].entered
        };
        let line = "#include \"/p/src/a.c\" /* clang -E -dI */\n";
        assert!(entered(&format!("{line}# 1 \"/p/src/a.c\" 1\nint a;\n")));
        assert!(entered(&format!("{line}\n  \n# 1 \"/p/src/a.c\" 1 3 4\n")));
        // Clang: a marker that sets the line of the includer comes first.
        let resync = "# 1 \"/p/build/unity.c\"\n# 1 \"/p/src/a.c\" 1\n";
        assert!(entered(&format!("{line}{resync}")));
        assert!(entered("#include <a.h>\n# 1 \"a.h\" 1\n"));
        for after in [
            "int a;\n# 1 \"/p/src/a.c\" 1\n",
            "# 1 \"/p/src/b.c\" 1\n",
            "# 1 \"/p/src/a.c\"\n",
            "# 1 \"/p/src/a.c\" 2\n",
            "# 1 \"/p/build/unity.c\" 2\n# 1 \"/p/src/a.c\" 1\n",
            "# 1 \"/p/src/a.cc\" 1\n",
            ")\";\n",
            "",
        ] {
            assert!(!entered(&format!("{line}{after}")), "{after:?}");
        }
    }

    /// A taken line that is not entered keeps its basedir in the digest (the basedir check keeps
    /// the folders then), and one that is entered does not.
    #[test]
    fn only_an_entered_line_loses_its_basedir_in_the_digest() {
        let basedirs = [b"/p/".to_vec()];
        let digest = |entered: bool, root: &str| {
            let text = format!("#include \"{root}src/a.c\"").into_bytes();
            let line = TakenLine {
                line: 3,
                text,
                entered,
            };
            taken_digest(&[line], &basedirs)
        };
        assert_eq!(digest(true, "/p/"), digest(true, ""));
        assert_ne!(digest(false, "/p/"), digest(false, ""));
        assert_eq!(digest(false, ""), digest(true, ""));
    }

    /// A line of `-dI` that is on another line gives the same text that is left, so the digest
    /// holds the line number: the two texts get two keys.
    #[test]
    fn a_taken_line_on_another_line_gives_another_digest() {
        let one = take_text("int a;\n#include <x.h> /* clang -E -dI */\n\nint b;\n");
        let two = take_text("int a;\n\n#include <x.h> /* clang -E -dI */\nint b;\n");
        assert_eq!(one.0, "int a;\n\n\nint b;\n");
        assert_eq!(one.0, two.0);
        assert!(one.1.is_some());
        assert_ne!(one.1, two.1);
        // A last line with no end of line leaves nothing.
        assert_eq!(take_text("int a;\n#include <x.h>").0, "int a;\n");
    }

    /// Preprocessed text that ends inside an include (a partial `-E` output) names fewer
    /// files than the compile reads: no entry. The whole text is the positive control, and
    /// each entered file comes with its marker and its includer.
    #[test]
    fn a_partial_preprocessed_text_writes_no_entry() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        std::fs::create_dir_all(cwd.join("inc")).unwrap();
        std::fs::write(cwd.join("x.c"), "#include <a.h>\n").unwrap();
        std::fs::write(cwd.join("inc/a.h"), "#include \"b.h\"\n").unwrap();
        std::fs::write(cwd.join("inc/b.h"), "int b;\n").unwrap();
        let whole = "# 1 \"x.c\"\n# 1 \"inc/a.h\" 1\n# 1 \"inc/b.h\" 1\nint b;\n\
                     # 2 \"inc/a.h\" 2\n# 2 \"x.c\" 2\n";
        let (kept, markers) = process_text(cwd, whole);
        assert_eq!(kept, Ok(()));
        let entered: Vec<_> = (markers.entered.iter())
            .map(|e| {
                (
                    String::from_utf8_lossy(&e.marker).into_owned(),
                    e.includer_folder.clone(),
                )
            })
            .collect();
        let wanted = [
            ("inc/a.h".to_owned(), PathBuf::from(".")),
            ("inc/b.h".to_owned(), PathBuf::from("inc")),
        ];
        assert_eq!(entered, wanted);
        assert_eq!(markers.entered[1].path, cwd.join("inc/b.h"));

        let partial = "# 1 \"x.c\"\n# 1 \"inc/a.h\" 1\n# 1 \"inc/b.h\" 1\nint b;\n";
        let (kept, _) = process_text(cwd, partial);
        assert_eq!(kept, Err(direct_rules::INCLUDE_NOT_MODELLED));
    }

    /// A marker that enters a file the entry does not record (here a folder) means more marker
    /// files than recorded includes: no entry.
    #[test]
    fn an_entered_file_that_is_not_recorded_writes_no_entry() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        std::fs::create_dir_all(cwd.join("sub")).unwrap();
        std::fs::write(cwd.join("x.c"), "int x;\n").unwrap();
        let text = "# 1 \"x.c\"\n# 1 \"sub\" 1\n# 2 \"x.c\" 2\n";
        let (kept, _) = process_text(cwd, text);
        assert_eq!(kept, Err(direct_rules::INCLUDE_NOT_MODELLED));
    }

    #[test]
    fn test_process_preprocessed_file_disables_cache_for_compressed_offload_bundle() {
        let input_file = Path::new("tests/test.hip");
        let mut bytes = b"CCOB\0\0\0\0\n# 1karg compressed payload".to_vec();
        let original_bytes = bytes.clone();
        let mut include_files = HashMap::new();

        let config = PreprocessorCacheModeConfig {
            use_preprocessor_cache_mode: true,
            ..Default::default()
        };
        let success = process_preprocessed_file(
            input_file,
            Path::new(""),
            &mut bytes,
            &mut include_files,
            config,
            std::time::SystemTime::now(),
            PanicFs,
            &mut Markers::default(),
        )
        .unwrap();

        assert_eq!(bytes, original_bytes);
        assert_eq!(success, Err(direct_rules::INCLUDE_NOT_MODELLED));
        assert!(include_files.is_empty());
    }

    #[test]
    fn test_process_preprocessed_file_line_directive() {
        let header = PathBuf::from("tests/test.h");
        let fs_impl = TestFs {
            metadata_results: Mutex::new(
                [(
                    header.clone(),
                    PreprocessorFileMetadata {
                        is_dir: false,
                        is_file: true,
                        modified: Some(Timestamp::new(12341234, 0)),
                        ctime_or_creation: None,
                    },
                )]
                .into_iter()
                .collect(),
            ),
            open_results: Mutex::new(
                [(
                    header.clone(),
                    Box::new(&b"contents"[..]) as Box<dyn std::io::Read>,
                )]
                .into_iter()
                .collect(),
            ),
        };
        let mut bytes = br#"#line 1 "tests/test.h"
int value;
"#
        .to_vec();
        let mut include_files = HashMap::new();

        let success = process_preprocessed_file(
            Path::new("tests/test.c"),
            Path::new(""),
            &mut bytes,
            &mut include_files,
            PreprocessorCacheModeConfig::activated(),
            std::time::SystemTime::now(),
            fs_impl,
            &mut Markers::default(),
        )
        .unwrap();

        assert_eq!(success, Ok(()));
        assert_eq!(
            include_files.get(&header).map(String::as_str),
            Some("a93900c371d997927c5bc568ea538bed59ae5c960021dcfe7b0b369da5267528")
        );
    }

    #[cfg(windows)]
    #[test]
    fn test_process_preprocessed_file_msvc_line_markers() {
        // As cl.exe -E writes a header included with quotes, and clang-cl -E one in the
        // working directory.
        let absolute = PathBuf::from(r"D:\t\src\foo.h");
        let relative = PathBuf::from("bar.h");
        let meta = PreprocessorFileMetadata {
            is_dir: false,
            is_file: true,
            modified: Some(Timestamp::new(12341234, 0)),
            ctime_or_creation: None,
        };
        let fs_impl = TestFs {
            metadata_results: Mutex::new(
                [(absolute.clone(), meta.clone()), (relative.clone(), meta)]
                    .into_iter()
                    .collect(),
            ),
            open_results: Mutex::new(
                [
                    (
                        absolute.clone(),
                        Box::new(&b"int foo;"[..]) as Box<dyn std::io::Read>,
                    ),
                    (
                        relative.clone(),
                        Box::new(&b"int bar;"[..]) as Box<dyn std::io::Read>,
                    ),
                ]
                .into_iter()
                .collect(),
            ),
        };
        let mut bytes = br#"#line 1 "src\\main.c"
#line 1 "D:\\t\\src\\foo.h"
int foo;
# 1 ".\\bar.h"
int bar;
"#
        .to_vec();
        let mut include_files = HashMap::new();

        let success = process_preprocessed_file(
            Path::new(r"src\main.c"),
            Path::new(""),
            &mut bytes,
            &mut include_files,
            PreprocessorCacheModeConfig::activated(),
            std::time::SystemTime::now(),
            fs_impl,
            &mut Markers::default(),
        )
        .unwrap();

        assert_eq!(success, Ok(()));
        assert_eq!(include_files.len(), 2);
        assert!(include_files.contains_key(&absolute));
        assert!(include_files.contains_key(&relative));
    }

    /// A filesystem interface that only panics to test that we don't access it.
    struct PanicFs;

    impl PreprocessorFSAbstraction for PanicFs {
        fn metadata(&self, path: impl AsRef<Path>) -> io::Result<PreprocessorFileMetadata> {
            panic!("called metadata at {}", path.as_ref().display());
        }

        fn open(&self, path: impl AsRef<Path>) -> io::Result<Box<dyn std::io::Read>> {
            panic!("called open at {}", path.as_ref().display());
        }
    }

    /// A filesystem interface that gives back expected values.
    struct TestFs {
        metadata_results: Mutex<VecDeque<(PathBuf, PreprocessorFileMetadata)>>,
        open_results: Mutex<VecDeque<(PathBuf, Box<dyn std::io::Read>)>>,
    }

    impl PreprocessorFSAbstraction for TestFs {
        fn metadata(&self, path: impl AsRef<Path>) -> io::Result<PreprocessorFileMetadata> {
            let (expected_path, meta) = self
                .metadata_results
                .lock()
                .unwrap()
                .pop_front()
                .expect("not enough 'metadata' results");
            assert_eq!(expected_path, path.as_ref(), "{}", path.as_ref().display());
            Ok(meta)
        }

        fn open(&self, path: impl AsRef<Path>) -> io::Result<Box<dyn std::io::Read>> {
            let (expected_path, impls_read) = self
                .open_results
                .lock()
                .unwrap()
                .pop_front()
                .expect("not enough 'open' results");
            assert_eq!(expected_path, path.as_ref(), "{}", path.as_ref().display());
            Ok(impls_read)
        }
    }

    // Short-circuit the parameters we don't need to change during tests
    fn do_single_preprocessor_line_call(
        line: &[u8],
        include_files: &mut HashMap<PathBuf, String>,
        fs_impl: &impl PreprocessorFSAbstraction,
        skip_system_headers: bool,
    ) -> PreprocessedLineAction {
        let input_file = Path::new("tests/test.c");

        let config = PreprocessorCacheModeConfig {
            use_preprocessor_cache_mode: true,
            skip_system_headers,
            ..Default::default()
        };

        let mut bytes = line.to_vec();
        let total_len = bytes.len();
        process_preprocessor_line(
            input_file,
            Path::new(""),
            include_files,
            config,
            std::time::SystemTime::now(),
            &mut bytes,
            0,
            0,
            &mut Digest::new(),
            total_len,
            &mut HashMap::new(),
            fs_impl,
            &mut Markers::default(),
        )
        .unwrap()
    }

    /// Test cases where we don't access the filesystem
    #[test]
    fn test_process_preprocessor_line_simple() {
        env_logger::builder()
            .is_test(true)
            .filter_level(log::LevelFilter::Debug)
            .try_init()
            .ok();

        let mut include_files = HashMap::new();
        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 0 "tests/test.c""#,
                &mut include_files,
                &PanicFs,
                true,
            ),
            ControlFlow::Continue((20, 20)),
        );
        assert_eq!(include_files.len(), 0);

        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 0 "<built-in>""#,
                &mut include_files,
                &PanicFs,
                true,
            ),
            ControlFlow::Continue((18, 18)),
        );
        assert_eq!(include_files.len(), 0);

        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 0 "<command-line>""#,
                &mut include_files,
                &PanicFs,
                true,
            ),
            ControlFlow::Continue((22, 22)),
        );
        assert_eq!(include_files.len(), 0);

        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 0 "<command-line>" 2"#,
                &mut include_files,
                &PanicFs,
                true,
            ),
            ControlFlow::Continue((22, 22)),
        );
        assert_eq!(include_files.len(), 0);

        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 1 "tests/test.c""#,
                &mut include_files,
                &PanicFs,
                true,
            ),
            ControlFlow::Continue((20, 20)),
        );
        assert_eq!(include_files.len(), 0);

        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 1 "/usr/include/stdc-predef.h" 1 3 4"#,
                &mut include_files,
                &PanicFs,
                true,
            ),
            ControlFlow::Continue((34, 34)),
        );
        assert_eq!(include_files.len(), 0);
    }

    /// Test cases where we test our tests...
    #[test]
    fn test_test_helpers() {
        env_logger::builder()
            .is_test(true)
            .filter_level(log::LevelFilter::Debug)
            .try_init()
            .ok();

        // Test PanicFs
        let res = std::panic::catch_unwind(|| {
            let mut include_files = HashMap::new();
            assert_eq!(
                do_single_preprocessor_line_call(
                    br#"// # 1 "/usr/include/stdc-predef.h" 1 3 4"#,
                    &mut include_files,
                    &PanicFs,
                    false,
                ),
                ControlFlow::Continue((34, 34)),
            );
        });
        assert_eq!(
            res.unwrap_err().downcast_ref::<String>().unwrap(),
            "called metadata at /usr/include/stdc-predef.h"
        );

        // Test TestFs's safeguard
        let res = std::panic::catch_unwind(|| {
            let mut include_files = HashMap::new();
            let fs_impl = TestFs {
                metadata_results: Mutex::new(VecDeque::new()),
                open_results: Mutex::new(VecDeque::new()),
            };
            assert_eq!(
                do_single_preprocessor_line_call(
                    br#"// # 33 "/usr/include/x86_64-linux-gnu/bits/libc-header-start.h" 3 4"#,
                    &mut include_files,
                    &fs_impl,
                    false,
                ),
                ControlFlow::Continue((34, 34)),
            );
        });
        assert_eq!(
            res.unwrap_err().downcast_ref::<String>().unwrap(),
            "not enough 'metadata' results"
        );
    }

    /// Test cases where we test filesystem access
    #[test]
    fn test_process_preprocessor_line_fs_access() {
        env_logger::builder()
            .is_test(true)
            .filter_level(log::LevelFilter::Debug)
            .try_init()
            .ok();

        // Test "too new" include file
        let mut include_files = HashMap::new();
        let fs_impl = TestFs {
            metadata_results: Mutex::new(
                [(
                    PathBuf::from("/usr/include/x86_64-linux-gnu/bits/libc-header-start.h"),
                    PreprocessorFileMetadata {
                        is_dir: false,
                        is_file: true,
                        modified: Some(Timestamp::new(i64::MAX - 1, 0)),
                        ctime_or_creation: None,
                    },
                )]
                .into_iter()
                .collect(),
            ),
            open_results: Mutex::new(VecDeque::new()),
        };
        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 33 "/usr/include/x86_64-linux-gnu/bits/libc-header-start.h" 3 4"#,
                &mut include_files,
                &fs_impl,
                false,
            ),
            // preprocessor cache mode is disabled: the include is newer than the compile
            ControlFlow::Break((63, 9, Err(direct_rules::TOO_NEW))),
        );

        // Test invalid include file is actually a dir
        let mut include_files = HashMap::new();
        let fs_impl = TestFs {
            metadata_results: Mutex::new(
                [(
                    PathBuf::from("/usr/include/x86_64-linux-gnu/bits/libc-header-start.h"),
                    PreprocessorFileMetadata {
                        is_dir: true,
                        is_file: false,
                        modified: Some(Timestamp::new(12341234, 0)),
                        ctime_or_creation: None,
                    },
                )]
                .into_iter()
                .collect(),
            ),
            open_results: Mutex::new(VecDeque::new()),
        };
        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 33 "/usr/include/x86_64-linux-gnu/bits/libc-header-start.h" 3 4"#,
                &mut include_files,
                &fs_impl,
                false,
            ),
            // preprocessor cache mode is *not* disabled,
            ControlFlow::Continue((63, 63)),
        );
        assert_eq!(include_files.len(), 0);

        // Test correct include file
        let mut include_files = HashMap::new();
        let fs_impl = TestFs {
            metadata_results: Mutex::new(
                [(
                    PathBuf::from("/usr/include/x86_64-linux-gnu/bits/libc-header-start.h"),
                    PreprocessorFileMetadata {
                        is_dir: false,
                        is_file: true,
                        modified: Some(Timestamp::new(12341234, 0)),
                        ctime_or_creation: None,
                    },
                )]
                .into_iter()
                .collect(),
            ),
            open_results: Mutex::new(
                [(
                    PathBuf::from("/usr/include/x86_64-linux-gnu/bits/libc-header-start.h"),
                    Box::new(&b"contents"[..]) as Box<dyn std::io::Read>,
                )]
                .into_iter()
                .collect(),
            ),
        };
        assert_eq!(
            do_single_preprocessor_line_call(
                br#"// # 33 "/usr/include/x86_64-linux-gnu/bits/libc-header-start.h" 3 4"#,
                &mut include_files,
                &fs_impl,
                false,
            ),
            ControlFlow::Continue((63, 63)),
        );
        assert_eq!(include_files.len(), 1);
        assert_eq!(
            include_files
                .get(Path::new(
                    "/usr/include/x86_64-linux-gnu/bits/libc-header-start.h",
                ))
                .unwrap(),
            // hash of `b"contents"`
            "a93900c371d997927c5bc568ea538bed59ae5c960021dcfe7b0b369da5267528",
        );
    }
}
