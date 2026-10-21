//! Prompt -> token ids, per-phrase attention mask and position ids (rea/findings/05, 07).
use anyhow::{anyhow, Result};
use tokenizers::Tokenizer;

const SPECIAL: [i64; 4] = [101, 102, 1012, 1029];

pub struct TextInputs {
    pub ids: Vec<i64>,
    pub position_ids: Vec<i64>,
    pub mask: Vec<bool>, // n*n, row-major
    pub phrases: Vec<String>,
    pub phrase_of_token: Vec<i32>,
}

pub fn normalize_prompt(prompt: &str) -> (String, Vec<String>) {
    let p = prompt.to_lowercase();
    let p = p.trim();
    let caption = if p.ends_with('.') { p.to_string() } else { format!("{p}.") };
    let phrases = p.trim_end_matches('.').split('.').map(|s| s.trim().to_string()).collect();
    (caption, phrases)
}

pub fn encode(tok: &Tokenizer, prompt: &str) -> Result<TextInputs> {
    let (caption, phrases) = normalize_prompt(prompt);
    let enc = tok.encode(caption, true).map_err(|e| anyhow!("{e}"))?;
    let ids: Vec<i64> = enc.get_ids().iter().map(|&i| i as i64).collect();
    let n = ids.len();
    let mut mask = vec![false; n * n];
    let mut pos = vec![0i64; n];
    let mut phrase_of_token = vec![-1i32; n];
    let (mut prev, mut ph) = (0usize, 0i32);
    for i in 0..n {
        if !SPECIAL.contains(&ids[i]) {
            continue;
        }
        if i == 0 || i == n - 1 {
            mask[i * n + i] = true;
        } else {
            for r in prev + 1..=i {
                for c in prev + 1..=i {
                    mask[r * n + c] = true;
                }
                pos[r] = (r - prev - 1) as i64;
            }
            phrase_of_token[prev + 1..i].fill(ph);
            ph += 1;
        }
        prev = i;
    }
    Ok(TextInputs { ids, position_ids: pos, mask, phrases, phrase_of_token })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caption_is_lowercase_with_a_trailing_dot() {
        let (caption, phrases) = normalize_prompt("Hard Hat. Head");
        assert_eq!(caption, "hard hat. head.");
        assert_eq!(phrases, vec!["hard hat", "head"]);
    }

    #[test]
    fn existing_dot_is_kept_once() {
        let (caption, phrases) = normalize_prompt("  Cat.  ");
        assert_eq!(caption, "cat.");
        assert_eq!(phrases, vec!["cat"]);
    }
}
