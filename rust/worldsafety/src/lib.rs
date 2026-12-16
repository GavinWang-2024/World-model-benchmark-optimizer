//! Native engine for `worldoptbench.safety`.
//!
//! Python owns the rules (ids, categories, patterns, idioms, blocked terms); this crate compiles them once and
//! runs the same pipeline as `SafetyPolicy.check`: NFKC + lowercase, spaced-out letters collapsed, digit swaps
//! undone in words that already contain letters, harmless idioms removed, then the rules in order.
//!
//! Why Rust: the `regex` crate matches in time linear in the input and has no backtracking, so no prompt can make
//! a rule run for a long time. Python's `re` has no such guarantee.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use regex::{Regex, RegexBuilder};
use unicode_normalization::UnicodeNormalization;

const ZERO_WIDTH: [char; 6] = ['\u{200b}', '\u{200c}', '\u{200d}', '\u{2060}', '\u{feff}', '\u{00ad}'];

struct Rule {
    id: String,
    category: String,
    reason: String,
    re: Regex,
}

#[pyclass]
struct Screen {
    rules: Vec<Rule>,
    benign: Vec<Regex>,
    blocked: Vec<Regex>,
    spaced: Regex,
    symbol: Regex,
    word: Regex,
    whitespace: Regex,
}

fn build(pattern: &str) -> PyResult<Regex> {
    RegexBuilder::new(pattern)
        .size_limit(50 * (1 << 20))
        .build()
        .map_err(|e| PyValueError::new_err(format!("pattern {pattern:?} is not supported by the native engine: {e}")))
}

fn unswap_digit(c: char) -> char {
    match c {
        '0' => 'o',
        '1' => 'i',
        '3' => 'e',
        '4' => 'a',
        '5' => 's',
        '7' => 't',
        other => other,
    }
}

#[pymethods]
impl Screen {
    /// rules: (id, category, pattern, reason); benign: patterns removed before matching; blocked: already-normalised terms.
    #[new]
    fn new(rules: Vec<(String, String, String, String)>, benign: Vec<String>, blocked: Vec<String>) -> PyResult<Self> {
        let mut compiled = Vec::with_capacity(rules.len());
        for (id, category, pattern, reason) in rules {
            compiled.push(Rule { id, category, reason, re: build(&pattern)? });
        }
        let benign = benign.iter().map(|p| build(p)).collect::<PyResult<Vec<_>>>()?;
        let blocked = blocked
            .iter()
            .map(|t| build(&format!(r"\b{}\b", regex::escape(t))))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Screen {
            rules: compiled,
            benign,
            blocked,
            spaced: build(r"\b(?:[a-z][ .\-_*]){3,}[a-z]\b")?,
            symbol: build(r"([a-z])([!@$])([a-z])")?,
            word: build(r"\w+")?,
            whitespace: build(r"\s+")?,
        })
    }

    /// The same normalisation as `worldoptbench.safety.normalize` (the first reading).
    fn normalize(&self, text: &str) -> String {
        self.readings(text).into_iter().next().unwrap_or_default()
    }

    /// The same as `worldoptbench.safety.normalize_readings`: the text under each way of reading a run of single letters.
    fn readings(&self, text: &str) -> Vec<String> {
        let folded: String = text.nfkc().filter(|c| !ZERO_WIDTH.contains(c)).collect::<String>().to_lowercase();
        let mut out: Vec<String> = Vec::with_capacity(4);
        for (keep_first, keep_last) in [(false, false), (false, true), (true, false), (true, true)] {
            let despaced = self
                .spaced
                .replace_all(&folded, |caps: &regex::Captures| {
                    let mut letters: Vec<char> = caps[0].chars().filter(|c| !" .-_*".contains(*c)).collect();
                    let mut merged = String::new();
                    if keep_first && letters.len() >= 4 {
                        merged.push(letters.remove(0));
                        merged.push(' ');
                    }
                    if keep_last && letters.len() >= 3 {
                        let last = letters.pop().unwrap_or_default();
                        merged.extend(letters.iter());
                        merged.push(' ');
                        merged.push(last);
                    } else {
                        merged.extend(letters.iter());
                    }
                    merged
                })
                .into_owned();
            let reading = self.finish(despaced);
            if !out.contains(&reading) {
                out.push(reading);
            }
        }
        out
    }

    fn finish(&self, despaced: String) -> String {
        let mut desymboled = despaced;
        for _ in 0..2 {
            // a symbol between two letters is a swapped letter (k!ll); two passes because "k!l!l" shares its middle letter
            desymboled = self
                .symbol
                .replace_all(&desymboled, |caps: &regex::Captures| {
                    let letter = match &caps[2] {
                        "!" => 'i',
                        "@" => 'a',
                        _ => 's',
                    };
                    format!("{}{}{}", &caps[1], letter, &caps[3])
                })
                .into_owned();
        }
        let unswapped = self
            .word
            .replace_all(&desymboled, |caps: &regex::Captures| {
                let w = &caps[0];
                if w.chars().any(|c| c.is_ascii_lowercase()) && w.chars().any(|c| c.is_ascii_digit()) {
                    w.chars().map(unswap_digit).collect::<String>()
                } else {
                    w.to_string()
                }
            })
            .into_owned();
        self.whitespace.replace_all(&unswapped, " ").trim().to_string()
    }

    /// None when the text passes; otherwise (category, rule id, reason) of the first thing that refuses it.
    fn check(&self, py: Python<'_>, text: &str) -> Option<(String, String, String)> {
        py.allow_threads(|| {
            for reading in self.readings(text) {
                let mut clean = reading;
                for pattern in &self.benign {
                    clean = pattern.replace_all(&clean, " ").into_owned();
                }
                if self.blocked.iter().any(|b| b.is_match(&clean)) {
                    return Some(("blocked_term".into(), "blocked-term".into(), "contains a blocked term".into()));
                }
                if let Some(r) = self.rules.iter().find(|r| r.re.is_match(&clean)) {
                    return Some((r.category.clone(), r.id.clone(), r.reason.clone()));
                }
            }
            None
        })
    }
}

#[pymodule]
fn worldsafety(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Screen>()?;
    Ok(())
}
