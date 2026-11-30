//! 自己回帰生成（KV cache なし。毎ステップ系列全体を再計算する）。

use nexyra_autograd::Graph;
use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_lm::TransformerLm;

use crate::Sampler;

/// 生成の設定。
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateConfig {
    /// 生成する最大トークン数（プロンプトは含まない）。0 は不正（[`Self::validate`]）。
    pub max_new_tokens: usize,
    /// 終端トークン。`None` なら終端判定をしない。
    pub eos_token: Option<u32>,
    /// 真（既定）なら eos を出した時点で終了する。偽なら eos を出力に含めるが止まらない。
    /// 真の場合も eos 自体は戻り値の末尾に含まれる。
    pub stop_on_eos: bool,
}

impl GenerateConfig {
    /// `max_new_tokens` を指定し、eos なし・`stop_on_eos = true` の設定を作る。
    pub fn new(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            eos_token: None,
            stop_on_eos: true,
        }
    }

    /// 設定の妥当性を検査する。`max_new_tokens == 0` は `Error::InvalidArgument`。
    pub fn validate(&self) -> Result<()> {
        if self.max_new_tokens == 0 {
            return Err(Error::invalid_argument(
                "GenerateConfig: max_new_tokens must be non-zero",
            ));
        }
        Ok(())
    }
}

/// 自己回帰生成器。モデルのパラメータ葉の数（`fixed_len`）を記録し、
/// 毎ステップ計算グラフをそこまで巻き戻して再構築する。
#[derive(Debug, Clone)]
pub struct Generator {
    fixed_len: usize,
}

impl Generator {
    /// モデル初期化直後の `graph.len()` を `fixed_len` として記録する。
    pub fn new(graph: &Graph) -> Self {
        Self {
            fixed_len: graph.len(),
        }
    }

    /// 記録済みのパラメータ葉の数。
    pub fn fixed_len(&self) -> usize {
        self.fixed_len
    }

    /// `tokens` 全体を forward し、最後の位置の logits からサンプルした次トークンを返す。
    ///
    /// 呼び出し前に `graph.truncate(fixed_len)` する。空・長すぎ・語彙外の token は
    /// `Error`（`InvalidArgument` / `IndexOutOfBounds`）。
    pub fn next_token(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        tokens: &[u32],
        sampler: &mut Sampler,
    ) -> Result<u32> {
        graph.truncate(self.fixed_len);
        let logits = lm.forward(graph, be, tokens)?;
        let vocab = lm.config().vocab_size;
        let data = graph.value(logits)?.to_vec();
        let start = tokens.len().saturating_sub(1) * vocab;
        let last = data
            .get(start..start + vocab)
            .ok_or_else(|| Error::invalid_argument("logits shape does not match [seq, vocab]"))?;
        sampler.sample(last)
    }

    /// プロンプトから自己回帰生成し、プロンプトを含む全トークン列を返す。
    ///
    /// 生成は次のいずれかで終了する: `max_new_tokens` 個を出した / eos を出して
    /// `stop_on_eos`（eos は戻り値の末尾に含まれる）/ 系列長が `max_seq_len` に達した。
    /// 空プロンプト・`max_seq_len` 超のプロンプト・語彙外 token・`max_new_tokens == 0`
    /// はエラー。プロンプトがちょうど `max_seq_len` なら何も生成せずプロンプトを返す。
    pub fn generate(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        prompt: &[u32],
        sampler: &mut Sampler,
        config: &GenerateConfig,
    ) -> Result<Vec<u32>> {
        config.validate()?;
        let cfg = lm.config();
        if prompt.is_empty() || prompt.len() > cfg.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "generate: prompt length {} must be in 1..={}",
                prompt.len(),
                cfg.max_seq_len
            )));
        }
        if let Some(&t) = prompt.iter().find(|&&t| t as usize >= cfg.vocab_size) {
            return Err(Error::invalid_argument(format!(
                "generate: prompt token {t} >= vocab_size {}",
                cfg.vocab_size
            )));
        }
        let mut tokens = prompt.to_vec();
        for _ in 0..config.max_new_tokens {
            if tokens.len() >= cfg.max_seq_len {
                break;
            }
            let next = self.next_token(graph, be, lm, &tokens, sampler)?;
            tokens.push(next);
            if config.stop_on_eos && config.eos_token == Some(next) {
                break;
            }
        }
        graph.truncate(self.fixed_len);
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SamplingConfig;
    use nexyra_backend_cpu::CpuBackend;
    use nexyra_lm::LmConfig;

    const V: usize = 8;

    fn setup(max_seq: usize) -> (Graph, CpuBackend, TransformerLm, Generator) {
        let mut g = Graph::new();
        let mut c = LmConfig::tiny(V);
        c.max_seq_len = max_seq;
        let lm = TransformerLm::init(&mut g, c, 7).unwrap();
        let gen = Generator::new(&g);
        (g, CpuBackend::new(), lm, gen)
    }

    fn greedy_s() -> Sampler {
        Sampler::new(SamplingConfig {
            temperature: 0.0,
            top_k: None,
            top_p: 1.0,
            seed: 0,
        })
        .unwrap()
    }

    fn random_s(seed: u64) -> Sampler {
        Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_k: None,
            top_p: 1.0,
            seed,
        })
        .unwrap()
    }

    fn run(max_new: usize, eos: Option<u32>, stop: bool, mut s: Sampler) -> Vec<u32> {
        let (mut g, be, lm, mut gen) = setup(64);
        let cfg = GenerateConfig {
            max_new_tokens: max_new,
            eos_token: eos,
            stop_on_eos: stop,
        };
        gen.generate(&mut g, &be, &lm, &[1, 2, 3], &mut s, &cfg)
            .unwrap()
    }

    #[test]
    fn length_prompt_and_vocab() {
        let out = run(5, None, true, greedy_s());
        assert_eq!(out.len(), 8);
        assert_eq!(&out[..3], &[1, 2, 3]);
        assert!(out.iter().all(|&t| (t as usize) < V));
    }

    #[test]
    fn deterministic() {
        assert_eq!(
            run(6, None, true, greedy_s()),
            run(6, None, true, greedy_s())
        );
        assert_eq!(
            run(6, None, true, random_s(42)),
            run(6, None, true, random_s(42))
        );
    }

    #[test]
    fn eos_stops_early_and_is_included() {
        let full = run(5, None, true, greedy_s());
        let first = full[3];
        let out = run(5, Some(first), true, greedy_s());
        assert_eq!(out, full[..4].to_vec());
    }

    #[test]
    fn eos_without_stop_continues() {
        let full = run(5, None, true, greedy_s());
        let out = run(5, Some(full[3]), false, greedy_s());
        assert_eq!(out, full);
    }

    #[test]
    fn stops_at_max_seq_len() {
        let (mut g, be, lm, mut gen) = setup(5);
        let mut s = greedy_s();
        let out = gen
            .generate(
                &mut g,
                &be,
                &lm,
                &[1, 2, 3],
                &mut s,
                &GenerateConfig::new(10),
            )
            .unwrap();
        assert_eq!(out.len(), 5);
        assert_eq!(g.len(), gen.fixed_len());
    }

    #[test]
    fn invalid_inputs() {
        let (mut g, be, lm, mut gen) = setup(5);
        let mut s = greedy_s();
        let c = GenerateConfig::new(2);
        assert!(gen.generate(&mut g, &be, &lm, &[], &mut s, &c).is_err());
        assert!(gen.generate(&mut g, &be, &lm, &[0; 6], &mut s, &c).is_err());
        assert!(gen
            .generate(&mut g, &be, &lm, &[V as u32], &mut s, &c)
            .is_err());
        assert!(gen
            .generate(&mut g, &be, &lm, &[1], &mut s, &GenerateConfig::new(0))
            .is_err());
    }
}
