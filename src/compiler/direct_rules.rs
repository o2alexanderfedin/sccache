//! Whether a C/C++ compile may use preprocessor cache mode (direct mode).
//!
//! One [`Decision`] per compile. It starts allowed and can only go down: the first rule that
//! refuses the compile stays, and nothing makes it allowed again. A refused compile reads no
//! direct entry and writes none. Anything that is not proven safe is refused: the compile then
//! runs the preprocessor, as with direct mode off.
//!
//! The rule names are the keys of the per-rule counts (`direct_not_allowed` in slicecache).

/// A flag that direct mode does not model.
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

#[cfg(test)]
mod test {
    use super::*;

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
}
