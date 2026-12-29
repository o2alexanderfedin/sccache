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

#[macro_use]
mod args;
mod c;
mod cicc;
mod clang;
pub mod compile_hook;
#[macro_use]
#[allow(clippy::module_inception)]
mod compiler;
mod cudafe;
mod diab;
pub mod direct_rules;
mod gcc;
mod linked;
mod msvc;
mod nvcc;
mod nvhpc;
pub mod out_dir;
mod path_defines;
mod preprocessor_cache;
pub mod proc_macro_remap;
mod ptxas;
mod rust;
pub mod search_list;
mod tasking_vx;
#[macro_use]
mod counted_array;

pub use crate::compiler::c::CCompilerKind;
pub use crate::compiler::compiler::*;
pub use crate::compiler::preprocessor_cache::PreprocessorCacheEntry;
pub use crate::compiler::preprocessor_cache::{
    FileClock, FileDigests, MAX_FILE_DIGESTS, SystemFileClock,
};
pub(crate) use crate::compiler::rust::NO_CRATE_TYPE_PASSED;
pub use crate::compiler::rust::is_rmeta_artifact_notification;
pub use crate::compiler::search_list::{MAX_SEARCH_LISTS, SearchListMemo};
