//! Which GPUs to build for.

use std::{env, fmt, process::Command};

/// A target such as `sm_89` or `sm_90a`, or PTX for cards that do not exist
/// yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    Card { number: u32, suffix: String },
    Ptx(u32),
}

/// Code for `sm_80` runs on every `sm_8x` card, and so on. The PTX at the end
/// is compiled by the driver of a card from a newer generation.
const ALL: [&str; 6] = ["sm_75", "sm_80", "sm_89", "sm_90", "sm_100", "sm_120"];
const ALL_PTX: u32 = 75;

impl Target {
    fn parse(text: &str) -> Result<Self, String> {
        let error = || format!("`{text}` is not a target; expected something like `sm_89`");
        let digits = text.trim().strip_prefix("sm_").ok_or_else(error)?;
        let end = digits
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(digits.len());
        let (number, suffix) = digits.split_at(end);
        if !["", "a", "f"].contains(&suffix) {
            return Err(error());
        }
        Ok(Self::Card {
            number: number.parse().map_err(|_| error())?,
            suffix: suffix.into(),
        })
    }

    /// The value for nvcc's `-gencode` option.
    pub fn gencode(&self) -> String {
        match self {
            Self::Card { number, suffix } => {
                format!("arch=compute_{number}{suffix},code=sm_{number}{suffix}")
            }
            Self::Ptx(number) => format!("arch=compute_{number},code=compute_{number}"),
        }
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Card { number, suffix } => write!(f, "sm_{number}{suffix}"),
            Self::Ptx(_) => f.write_str("newer cards"),
        }
    }
}

/// Reads `NN_TARGETS`.
pub fn wanted() -> Result<Vec<Target>, String> {
    let setting = env::var("NN_TARGETS").unwrap_or_default();
    match setting.trim() {
        "" | "native" => match installed() {
            cards if cards.is_empty() => all(),
            cards => Ok(cards),
        },
        "all" => all(),
        list => list.split(',').map(Target::parse).collect(),
    }
}

fn all() -> Result<Vec<Target>, String> {
    let mut targets = ALL
        .iter()
        .map(|t| Target::parse(t))
        .collect::<Result<Vec<_>, _>>()?;
    targets.push(Target::Ptx(ALL_PTX));
    Ok(targets)
}

/// The GPUs in this machine.
fn installed() -> Vec<Target> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output();
    match output {
        Ok(output) if output.status.success() => {
            from_capabilities(&String::from_utf8_lossy(&output.stdout))
        }
        _ => Vec::new(),
    }
}

/// Reads lines such as `8.9`.
fn from_capabilities(text: &str) -> Vec<Target> {
    let mut targets = Vec::new();
    for line in text.lines() {
        let name = format!("sm_{}", line.trim().replace('.', ""));
        if let Ok(target) = Target::parse(&name)
            && !targets.contains(&target)
        {
            targets.push(target);
        }
    }
    targets
}

/// Leaves out targets that are too old for a kernel.
pub fn for_kernel(source: &str, targets: &[Target]) -> Result<Vec<Target>, String> {
    let note = source
        .lines()
        .find_map(|line| line.strip_prefix("// nn-build: min-target "));
    let Some(note) = note else {
        return Ok(targets.to_vec());
    };
    let Target::Card { number: min, .. } = Target::parse(note)? else {
        return Ok(targets.to_vec());
    };
    // Kernels that need certain cards also need to be built for them exactly,
    // so PTX is left out.
    let new_enough = |t: &&Target| matches!(t, Target::Card { number, .. } if *number >= min);
    Ok(targets.iter().filter(new_enough).cloned().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_names() {
        assert_eq!(
            Target::parse("sm_90a").unwrap().gencode(),
            "arch=compute_90a,code=sm_90a"
        );
        assert_eq!(Target::parse(" sm_120").unwrap().to_string(), "sm_120");
        for bad in ["", "90", "sm_", "sm_90x", "sm_a", "gfx942"] {
            assert!(Target::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn reads_the_installed_cards() {
        let cards = from_capabilities("8.9\n8.9\n12.0\n[N/A]\n");
        let names: Vec<String> = cards.iter().map(ToString::to_string).collect();
        assert_eq!(names, ["sm_89", "sm_120"]);
    }

    #[test]
    fn skips_old_cards_when_a_kernel_says_so() {
        let targets = all().unwrap();
        assert_eq!(for_kernel("// any", &targets).unwrap().len(), 7);
        let source = "// Fast.\n// nn-build: min-target sm_90\n";
        let names: Vec<String> = for_kernel(source, &targets)
            .unwrap()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(names, ["sm_90", "sm_100", "sm_120"]);
    }
}
