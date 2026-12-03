//! トークンサンプリング（greedy / temperature / top-k / top-p）。
//!
//! # 非有限値の扱い
//!
//! - `NaN` は `-inf` として扱う（選ばれない）。ただし [`greedy`] は全要素が
//!   `NaN` のときエラーを返す。
//! - `+inf` は最大値として扱う。`+inf` が複数あれば同値の最大として扱い、
//!   [`greedy`] は最小インデックス、[`Sampler::sample`]（温度 > 0）は
//!   `+inf` の要素間で一様にサンプルする。
//! - `-inf` は確率 0。[`Sampler::sample`] は選択可能な要素（`NaN`/`-inf`
//!   以外）が無いとエラーを返す。

use nexyra_core::{Error, Result};

/// サンプリング設定。
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingConfig {
    /// 温度。0 で greedy。0 以上かつ有限。
    pub temperature: f32,
    /// 上位 k 個に制限する。`None` で無制限。`Some(0)` は不正。
    pub top_k: Option<usize>,
    /// nucleus 閾値。`(0, 1]`。1 で無効。
    pub top_p: f32,
    /// PRNG のシード。0 でもよい。
    pub seed: u64,
    /// 繰り返しペナルティ。1.0 で無効。1.0 以上かつ有限。
    pub repetition_penalty: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: None,
            top_p: 1.0,
            seed: 0,
            repetition_penalty: 1.0,
        }
    }
}

/// 設定と決定的 PRNG 状態を持つサンプラ。
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplingConfig,
    state: u64,
    /// これまでに観測したトークン。繰り返しペナルティに使う。
    seen: Vec<bool>,
}

/// splitmix64 の 1 ステップ（シード拡散用）。
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// logits の最大値の最小インデックスを返す。`NaN` は無視し、全て `NaN` ならエラー。
///
/// 空入力は [`Error::InvalidArgument`]。`+inf` は最大、`-inf` は通常の最小値扱い。
pub fn greedy(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err(Error::invalid_argument("logits must not be empty"));
    }
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.map_or(true, |(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    let (idx, _) = best.ok_or_else(|| Error::invalid_argument("logits are all NaN"))?;
    to_token(idx)
}

fn to_token(idx: usize) -> Result<u32> {
    u32::try_from(idx).map_err(|_| Error::invalid_argument("vocabulary too large for u32"))
}

impl Sampler {
    /// 設定を検証してサンプラを作る。
    ///
    /// `temperature` は有限で 0 以上、`top_p` は `(0, 1]`、`top_k` は `Some(0)` 不可。
    pub fn new(config: SamplingConfig) -> Result<Self> {
        if !config.temperature.is_finite() || config.temperature < 0.0 {
            return Err(Error::invalid_argument(
                "temperature must be finite and >= 0",
            ));
        }
        if !(config.top_p > 0.0 && config.top_p <= 1.0) {
            return Err(Error::invalid_argument("top_p must be in (0, 1]"));
        }
        if config.top_k == Some(0) {
            return Err(Error::invalid_argument("top_k must be >= 1"));
        }
        if !config.repetition_penalty.is_finite() || config.repetition_penalty < 1.0 {
            return Err(Error::invalid_argument(
                "repetition_penalty must be finite and >= 1",
            ));
        }
        // seed=0 でも xorshift の不動点（状態 0）にならないよう拡散する。
        let mut state = splitmix64(config.seed);
        if state == 0 {
            state = 0x9E37_79B9_7F4A_7C15;
        }
        Ok(Self {
            config,
            state,
            seen: Vec::new(),
        })
    }

    /// 現在の設定を返す。
    pub fn config(&self) -> &SamplingConfig {
        &self.config
    }

    /// xorshift64* で次の乱数を得る。
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// `[0, 1)` の一様乱数（上位 53 ビット）。
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// logits から 1 トークンをサンプルする。
    ///
    /// `temperature == 0` は [`greedy`] と同じ。それ以外は softmax(logits / T)
    /// → top-k → top-p（累積確率が `top_p` 以上になる最小の上位集合、最低 1 個）
    /// → 再正規化 → PRNG で抽選。確率が同じ要素はインデックスの小さい方が上位。
    /// 非有限値の扱いはモジュール doc を参照。
    ///
    /// `repetition_penalty > 1.0` のときは、[`Self::observe`] とそれまでの生成で
    /// 観測したトークンの logit を抑えてから抽選する。
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        if logits.is_empty() {
            return Err(Error::invalid_argument("logits must not be empty"));
        }
        let adjusted = self.penalized(logits);
        let logits = adjusted.as_deref().unwrap_or(logits);
        let token = if self.config.temperature == 0.0 {
            greedy(logits)?
        } else {
            self.sample_probs(logits)?
        };
        self.remember(token);
        Ok(token)
    }

    /// 観測済みトークンに繰り返しペナルティを適用した logits を返す。
    /// ペナルティが 1.0（無効）なら `None`。
    fn penalized(&self, logits: &[f32]) -> Option<Vec<f32>> {
        let penalty = self.config.repetition_penalty;
        if penalty <= 1.0 {
            return None;
        }
        let mut out = logits.to_vec();
        for (i, seen) in self.seen.iter().enumerate().take(out.len()) {
            if !*seen {
                continue;
            }
            if out[i] > 0.0 {
                out[i] /= penalty;
            } else {
                out[i] *= penalty;
            }
        }
        Some(out)
    }

    /// 指定したトークンを「観測済み」として記録する。プロンプトを渡すのに使う。
    pub fn observe(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.remember(token);
        }
    }

    fn remember(&mut self, token: u32) {
        let index = token as usize;
        if self.seen.len() <= index {
            self.seen.resize(index + 1, false);
        }
        self.seen[index] = true;
    }

    /// 温度 > 0 の抽選本体。
    fn sample_probs(&mut self, logits: &[f32]) -> Result<u32> {
        let t = f64::from(self.config.temperature);
        let max = logits
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .fold(f32::NEG_INFINITY, f32::max);
        if max == f32::NEG_INFINITY {
            return Err(Error::invalid_argument("no selectable logits"));
        }
        // (index, 未正規化確率)。最大値減算で exp は <= 1、温度が極小でも
        // 0 に潰れるだけでオーバーフローも 0 除算も起きない。
        let mut cand: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let w = if v.is_nan() {
                    0.0
                } else if max == f32::INFINITY {
                    if v == f32::INFINITY {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    ((f64::from(v) - f64::from(max)) / t).exp()
                };
                (i, w)
            })
            .filter(|&(_, w)| w > 0.0)
            .collect();
        cand.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if let Some(k) = self.config.top_k {
            cand.truncate(k);
        }
        let total: f64 = cand.iter().map(|c| c.1).sum();
        let top_p = f64::from(self.config.top_p);
        if top_p < 1.0 {
            let mut cum = 0.0;
            let mut keep = cand.len();
            for (n, c) in cand.iter().enumerate() {
                cum += c.1 / total;
                if cum >= top_p {
                    keep = n + 1;
                    break;
                }
            }
            cand.truncate(keep.max(1));
        }
        let total: f64 = cand.iter().map(|c| c.1).sum();
        let r = self.next_f64() * total;
        let mut acc = 0.0;
        for &(i, w) in &cand {
            acc += w;
            if r < acc {
                return to_token(i);
            }
        }
        // 丸め誤差で到達しうる: 最後の候補を返す。
        to_token(cand.last().map(|c| c.0).unwrap_or(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(temperature: f32, top_k: Option<usize>, top_p: f32, seed: u64) -> Sampler {
        Sampler::new(SamplingConfig {
            temperature,
            top_k,
            top_p,
            seed,
            repetition_penalty: 1.0,
        })
        .unwrap()
    }

    #[test]
    fn greedy_is_argmax_with_lowest_index_on_ties() {
        assert_eq!(greedy(&[1.0, 3.0, 2.0]).unwrap(), 1);
        assert_eq!(greedy(&[3.0, 3.0, 1.0]).unwrap(), 0);
        assert_eq!(greedy(&[f32::NAN, -1.0, f32::NAN]).unwrap(), 1);
        assert_eq!(greedy(&[1.0, f32::INFINITY, f32::INFINITY]).unwrap(), 1);
    }

    #[test]
    fn zero_temperature_matches_greedy() {
        let logits = [0.1, 2.0, -1.0, 2.0];
        let mut s = sampler(0.0, Some(3), 0.9, 7);
        for _ in 0..10 {
            assert_eq!(s.sample(&logits).unwrap(), greedy(&logits).unwrap());
        }
    }

    #[test]
    fn high_temperature_approaches_uniform() {
        let logits = [1.0, 0.0, -1.0, 0.5];
        let mut s = sampler(1000.0, None, 1.0, 42);
        let mut counts = [0usize; 4];
        for _ in 0..4000 {
            counts[s.sample(&logits).unwrap() as usize] += 1;
        }
        for c in counts {
            assert!((800..1200).contains(&c), "counts {counts:?}");
        }
    }

    #[test]
    fn tiny_temperature_is_stable() {
        let mut s = sampler(1e-30, None, 1.0, 1);
        for _ in 0..20 {
            assert_eq!(s.sample(&[1.0, 5.0, 3.0]).unwrap(), 1);
        }
    }

    #[test]
    fn top_k_one_is_argmax() {
        let mut s = sampler(5.0, Some(1), 1.0, 3);
        for _ in 0..50 {
            assert_eq!(s.sample(&[0.0, 1.0, 4.0, 3.0]).unwrap(), 2);
        }
    }

    #[test]
    fn top_k_larger_than_vocab_is_ok() {
        let mut s = sampler(1.0, Some(100), 1.0, 3);
        assert!(s.sample(&[0.0, 1.0]).unwrap() < 2);
    }

    #[test]
    fn small_top_p_keeps_only_likely_token() {
        let mut s = sampler(1.0, None, 0.5, 9);
        for _ in 0..100 {
            assert_eq!(s.sample(&[10.0, 0.0, 0.0]).unwrap(), 0);
        }
    }

    #[test]
    fn same_seed_reproduces_and_different_seed_differs() {
        let logits = [0.0; 16];
        let run = |seed| {
            let mut s = sampler(1.0, None, 1.0, seed);
            (0..32)
                .map(|_| s.sample(&logits).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(run(5), run(5));
        assert_ne!(run(5), run(6));
        assert_eq!(run(0), run(0));
        // seed=0 でも縮退しない。
        let z = run(0);
        assert!(z.iter().any(|&t| t != z[0]));
    }

    #[test]
    fn repetition_penalty_avoids_observed_token() {
        let mut s = Sampler::new(SamplingConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplingConfig::default()
        })
        .unwrap();
        s.observe(&[1]);
        // token 1 が最大だが、観測済みなので 1.0 / 2 = 0.5 に下がり token 0 が勝つ。
        assert_eq!(s.sample(&[0.9, 1.0]).unwrap(), 0);
    }

    #[test]
    fn repetition_penalty_records_sampled_tokens() {
        let mut s = Sampler::new(SamplingConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplingConfig::default()
        })
        .unwrap();
        assert_eq!(s.sample(&[0.9, 1.0]).unwrap(), 1);
        // 直前の 1 がペナルティを受け、次は 0 が選ばれる。
        assert_eq!(s.sample(&[0.9, 1.0]).unwrap(), 0);
    }

    #[test]
    fn invalid_inputs_and_non_finite() {
        let mut s = sampler(1.0, None, 1.0, 0);
        assert!(s.sample(&[]).is_err());
        assert!(greedy(&[]).is_err());
        assert!(greedy(&[f32::NAN, f32::NAN]).is_err());
        assert!(s.sample(&[f32::NAN, f32::NAN]).is_err());
        assert!(s.sample(&[f32::NEG_INFINITY]).is_err());
        for bad in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(Sampler::new(SamplingConfig {
                temperature: bad,
                ..SamplingConfig::default()
            })
            .is_err());
        }
        for bad in [0.0, -0.1, 1.5, f32::NAN] {
            assert!(Sampler::new(SamplingConfig {
                top_p: bad,
                ..SamplingConfig::default()
            })
            .is_err());
        }
        assert!(Sampler::new(SamplingConfig {
            top_k: Some(0),
            ..SamplingConfig::default()
        })
        .is_err());
        for bad in [0.5, f32::NAN, f32::INFINITY] {
            assert!(Sampler::new(SamplingConfig {
                repetition_penalty: bad,
                ..SamplingConfig::default()
            })
            .is_err());
        }
        // NaN は選ばれない。+inf は選ばれる。
        for _ in 0..50 {
            assert_eq!(s.sample(&[f32::NAN, 0.0, f32::NEG_INFINITY]).unwrap(), 1);
            assert_eq!(s.sample(&[0.0, f32::INFINITY, 1.0]).unwrap(), 1);
        }
    }
}
