//! Guard (a) of option P: each use of the spelling A in the preprocessed text must be a use
//! that the compiler cannot fold at `-O0`.

/// Why a use of `spelling` in the preprocessed `text` may let the compiler fold its bytes into
/// the object, or `None` when each use is a known safe shape.
pub fn refusal(_text: &[u8], _spelling: &[u8]) -> Option<&'static str> {
    None
}

#[cfg(test)]
mod test {
    use super::*;

    const A: &str = "/././././././././root/p";

    /// Declarations that the cases use, as a header would give them.
    const PRELUDE: &str = r#"
# 1 "/root/p/prelude.h"
int strcmp(const char *, const char *);
void f(const char *);
void f2(int, const char *);
int exists(int);
constexpr bool c(const char *p) { return p[0] == 'w'; }
consteval int ce(const char *p) { return p[0]; }
namespace fs { class path { public: path(const char *); path operator/(const char *) const; }; }
namespace cx { class path { public: constexpr path(const char *p) : w(p[0]) {} char w; }; }
struct E { constexpr E(const char *p) : w(p[0]) {} char w; };
using EA = E;
typedef fs::path P2;
template <class T> struct X {};
struct O { O &operator<<(const char *); };
"#;

    fn text(body: &str) -> Vec<u8> {
        format!(
            "{PRELUDE}# 20 \"/root/p/w.cpp\"\n{}\n",
            body.replace("@", A)
        )
        .into_bytes()
    }

    fn check(body: &str) -> Option<&'static str> {
        refusal(&text(body), A.as_bytes())
    }

    #[test]
    fn whole_string_uses_are_accepted() {
        let cases = [
            r#"void g() { f("@/data"); }"#,
            r#"void g() { f("@" "/data"); }"#,
            r#"void g() { f2(1, "@/data"); }"#,
            r#"void g() { fs::path p = fs::path{"@/data"} / "x"; }"#,
            r#"void g() { fs::path p("@"); }"#,
            r#"void g() { fs::path p{"@"}; }"#,
            r#"void g() { const char *p("@"); f(p); }"#,
            r#"void g() { P2 p = P2("@"); }"#,
            r#"void g() { fs::path("@").operator/("x"); }"#,
            r#"void g(O &o) { o << "@/data" << "\n"; }"#,
            r#"const char *d = "@/data";"#,
            r#"char const *d = "@/data";"#,
            r#"static char buf[] = "@/data";"#,
            r#"const char *dir() { return "@/data"; }"#,
            r#"void g() { const char *p; p = "@"; f(p); }"#,
            r#"void g() { if (exists(fs::path{"@"} == 0)) {} }"#,
            r#"struct S { const char *p; }; static S s = { "@" };"#,
            r#"void g() { const char *a[] = { "@/a", "@/b" }; f(a[0]); }"#,
        ];
        for case in cases {
            assert_eq!(check(case), None, "{case}");
        }
        // No use at all, and a raw root in a line marker.
        assert_eq!(check("int x;"), None);
    }

    #[test]
    fn each_use_that_can_fold_is_refused() {
        let cases = [
            // The bytes, directly.
            r#"int g() { return "@"[3] == 'w'; }"#,
            r#"int g() { return 3["@"] == 'w'; }"#,
            r#"int g() { return *"@" == '/'; }"#,
            r#"void g() { f("@" + 3); }"#,
            r#"int g() { return "@" ? 1 : 2; }"#,
            r#"void g(int b) { f(b ? "@" : "x"); }"#,
            // Constant evaluation.
            r#"constexpr const char *d = "@";"#,
            r#"constinit const char *d = "@";"#,
            r#"static_assert(sizeof("@") > 1, "x");"#,
            r#"int n = sizeof("@");"#,
            r#"int g() { if constexpr (c("@")) return 1; return 2; }"#,
            r#"X<"@"> x;"#,
            r#"template <class T> void t() { f("@"); }"#,
            r#"enum { N = sizeof("@") };"#,
            r#"auto l = [] { f("@"); };"#,
            r#"void g() { [](const char *p) { f(p); }("@"); }"#,
            // Calls that can fold.
            r#"int g() { return c("@") ? 7 : 3; }"#,
            r#"int g() { return ce("@"); }"#,
            r#"int g() { return strcmp("@", "x"); }"#,
            r#"int g() { return __builtin_strlen("@"); }"#,
            r#"void g() { undeclared("@"); }"#,
            r#"void g() { cx::path p{"@"}; }"#,
            r#"void g() { auto p = cx::path("@"); }"#,
            r#"void g() { f<int>("@"); }"#,
            r#"void g() { (f)("@"); }"#,
            r#"void g(fs::path q) { q.find("@"); }"#,
            r#"int g() { if ("@") return 1; return 2; }"#,
            r#"void g(O &o) { auto r = o << "@"; }"#,
            // Variables that the compiler can read.
            r#"const char d[] = "@";"#,
            r#"void g() { const char d[] = "@"; f(d); }"#,
            r#"const char *const d = "@";"#,
            r#"void g() { const char *const &r = "@"; }"#,
            r#"static EA e = "@";"#,
            r#"static E e = "@";"#,
            r#"void g() { E e{"@"}; }"#,
            r#"struct S { const char *p; }; static const S s = { "@" };"#,
            // Literal forms.
            r#"auto s = "@"_x;"#,
            r#"const wchar_t *w = L"@";"#,
            r#"const char *u = u8"@";"#,
            r#"const char *r = R"(@)";"#,
            "const char *d = \"@\";\n#pragma message(\"@\")",
        ];
        for case in cases {
            assert!(check(case).is_some(), "{case}");
        }
    }

    #[test]
    fn the_spelling_in_a_line_marker_is_refused() {
        let body = "# 1 \"@/x.h\"\nint x;";
        assert!(check(body).is_some());
    }

    #[test]
    fn unbalanced_text_is_refused() {
        assert!(check(r#"void g() { f("@"); "#).is_some());
        assert!(check(r#"void g() { f("@")); }"#).is_some());
    }
}
