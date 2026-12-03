//! 自己回帰生成（KV cache なし。毎ステップ系列全体を再計算する）。

use nexyra_autograd::Graph;
use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_lm::{LmBatchCache, LmCache, TransformerLm};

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
        sampler.observe(&tokens);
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

/// KV cache 付きの自己回帰生成器（推論専用）。
///
/// [`Generator`] と同じ `fixed_len` の扱いで、最初のステップはプロンプト全体、
/// 以降は直前の 1 トークンだけを [`TransformerLm::forward_step`] に渡す。
/// greedy では [`Generator`] と同じ列を返す（数値誤差の範囲で同一の logits）。
/// `generate` の呼び出しごとにキャッシュは作り直される。
#[derive(Debug, Clone)]
pub struct CachedGenerator {
    fixed_len: usize,
    cache: LmCache,
}

impl CachedGenerator {
    /// モデル初期化直後の `graph.len()` を `fixed_len` として記録し、空のキャッシュを作る。
    pub fn new(graph: &Graph, lm: &TransformerLm) -> Self {
        Self {
            fixed_len: graph.len(),
            cache: lm.new_cache(),
        }
    }

    /// 記録済みのパラメータ葉の数。
    pub fn fixed_len(&self) -> usize {
        self.fixed_len
    }

    /// プロンプトから生成し、プロンプトを含む全トークン列を返す。
    /// 終了条件とエラーは [`Generator::generate`] と同じ。毎ステップ `graph.truncate(fixed_len)` する。
    pub fn generate(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        prompt: &[u32],
        sampler: &mut Sampler,
        config: &GenerateConfig,
    ) -> Result<Vec<u32>> {
        self.generate_stream(graph, be, lm, prompt, sampler, config, |_| Ok(()))
    }

    /// [`CachedGenerator::generate`] と同じ生成を行い、生成した各トークン（eos を含む）を
    /// 列へ追加した直後に `on_token` へ渡す。戻り値は `generate` と同じ全トークン列。
    ///
    /// `on_token` が `Err` を返すとそこで生成を打ち切り、そのエラーを返す
    /// （この場合 `graph` は巻き戻されないので、呼び出し側で `truncate(fixed_len)` すること）。
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        prompt: &[u32],
        sampler: &mut Sampler,
        config: &GenerateConfig,
        mut on_token: impl FnMut(u32) -> Result<()>,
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
        self.cache.reset();
        let mut tokens = prompt.to_vec();
        sampler.observe(&tokens);
        let vocab = cfg.vocab_size;
        for step in 0..config.max_new_tokens {
            if tokens.len() >= cfg.max_seq_len {
                break;
            }
            graph.truncate(self.fixed_len);
            let input = if step == 0 {
                &tokens[..]
            } else {
                &tokens[tokens.len() - 1..]
            };
            let logits = lm.forward_step(graph, be, input, &mut self.cache)?;
            let data = graph.value(logits)?.to_vec();
            let start = (input.len() - 1) * vocab;
            let last = data.get(start..start + vocab).ok_or_else(|| {
                Error::invalid_argument("logits shape does not match [seq, vocab]")
            })?;
            let next = sampler.sample(last)?;
            tokens.push(next);
            on_token(next)?;
            if config.stop_on_eos && config.eos_token == Some(next) {
                break;
            }
        }
        graph.truncate(self.fixed_len);
        Ok(tokens)
    }
}

/// KV cache を使うバッチ生成器。
///
/// プロンプトは系列ごとに個別に prefill し、その後は全系列を 1 トークンずつ
/// まとめて進める。`max_new_tokens` / `max_seq_len` / eos で終わった系列は
/// cache から取り除き、残りだけで続ける。
#[derive(Debug, Clone)]
pub struct CachedBatchGenerator {
    fixed_len: usize,
    cache: LmBatchCache,
}

impl CachedBatchGenerator {
    /// モデル初期化直後の `graph.len()` を記録し、空のバッチ cache を作る。
    pub fn new(graph: &Graph, lm: &TransformerLm, batch: usize) -> Self {
        Self {
            fixed_len: graph.len(),
            cache: lm.new_batch_cache(batch),
        }
    }

    /// 記録済みのパラメータ葉の数。
    pub fn fixed_len(&self) -> usize {
        self.fixed_len
    }

    /// プロンプト列から生成し、各系列のプロンプトを含む全トークン列を返す。
    ///
    /// `samplers` は系列数と同じ長さで、各系列が独立にサンプリングする。
    /// プロンプトは系列ごとに長さが違ってよい。呼び出しごとに cache は作り直される。
    pub fn generate(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        prompts: &[&[u32]],
        samplers: &mut [Sampler],
        config: &GenerateConfig,
    ) -> Result<Vec<Vec<u32>>> {
        config.validate()?;
        let cfg = lm.config();
        let batch = prompts.len();
        if batch == 0 || samplers.len() != batch {
            return Err(Error::invalid_argument(format!(
                "batch generate: {} prompts and {} samplers must match and be non-zero",
                prompts.len(),
                samplers.len()
            )));
        }
        for prompt in prompts {
            if prompt.is_empty() || prompt.len() > cfg.max_seq_len {
                return Err(Error::invalid_argument(format!(
                    "batch generate: prompt length {} must be in 1..={}",
                    prompt.len(),
                    cfg.max_seq_len
                )));
            }
            if let Some(&t) = prompt.iter().find(|&&t| t as usize >= cfg.vocab_size) {
                return Err(Error::invalid_argument(format!(
                    "batch generate: prompt token {t} >= vocab_size {}",
                    cfg.vocab_size
                )));
            }
        }

        self.cache = lm.new_batch_cache(batch);
        let mut tokens: Vec<Vec<u32>> = prompts.iter().map(|p| p.to_vec()).collect();
        let mut logits: Vec<Vec<f32>> = Vec::with_capacity(batch);
        for (s, prompt) in prompts.iter().enumerate() {
            graph.truncate(self.fixed_len);
            let mut cache = lm.new_cache();
            let node = lm.forward_step(graph, be, prompt, &mut cache)?;
            let all = graph.value(node)?.to_vec();
            let start = (prompt.len() - 1) * cfg.vocab_size;
            logits.push(all[start..start + cfg.vocab_size].to_vec());
            for (dst, src) in self.cache.layers.iter_mut().zip(&cache.layers) {
                dst[s] = src.clone();
            }
            self.cache.lens[s] = prompt.len();
            samplers[s].observe(prompt);
        }
        graph.truncate(self.fixed_len);

        let mut active: Vec<usize> = (0..batch).collect();
        let mut generated = vec![0usize; batch];
        while !active.is_empty() {
            let mut keep = Vec::new();
            let mut step_seqs = Vec::new();
            let mut step_tokens = Vec::new();
            for (pos, &s) in active.iter().enumerate() {
                if generated[s] >= config.max_new_tokens || tokens[s].len() >= cfg.max_seq_len {
                    continue;
                }
                let next = samplers[s].sample(&logits[s])?;
                tokens[s].push(next);
                generated[s] += 1;
                let stop = config.stop_on_eos && config.eos_token == Some(next);
                let full =
                    generated[s] >= config.max_new_tokens || tokens[s].len() >= cfg.max_seq_len;
                if !stop && !full {
                    keep.push(pos);
                    step_seqs.push(s);
                    step_tokens.push(next);
                }
            }
            if keep.is_empty() {
                break;
            }
            self.cache.retain(&keep);
            active = keep.iter().map(|&pos| active[pos]).collect();
            graph.truncate(self.fixed_len);
            let node = lm.forward_step_batch(graph, be, &step_tokens, &mut self.cache)?;
            let got = graph.value(node)?.to_vec();
            for (row, &s) in step_seqs.iter().enumerate() {
                logits[s] = got[row * cfg.vocab_size..(row + 1) * cfg.vocab_size].to_vec();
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
            repetition_penalty: 1.0,
        })
        .unwrap()
    }

    fn random_s(seed: u64) -> Sampler {
        Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_k: None,
            top_p: 1.0,
            seed,
            repetition_penalty: 1.0,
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

    fn cached_run(max_new: usize, max_seq: usize, mut s: Sampler) -> Vec<u32> {
        let (mut g, be, lm, _) = setup(max_seq);
        let mut cg = CachedGenerator::new(&g, &lm);
        let out = cg
            .generate(
                &mut g,
                &be,
                &lm,
                &[1, 2, 3],
                &mut s,
                &GenerateConfig::new(max_new),
            )
            .unwrap();
        assert_eq!(g.len(), cg.fixed_len());
        out
    }

    fn individual(prompt: &[u32], max_new: usize, max_seq: usize) -> Vec<u32> {
        let (mut g, be, lm, _) = setup(max_seq);
        let mut cg = CachedGenerator::new(&g, &lm);
        cg.generate(
            &mut g,
            &be,
            &lm,
            prompt,
            &mut greedy_s(),
            &GenerateConfig::new(max_new),
        )
        .unwrap()
    }

    #[test]
    fn batch_generator_matches_individual() {
        let (mut g, be, lm, _) = setup(64);
        let prompts: Vec<&[u32]> = vec![&[1], &[1, 2, 3], &[2, 3, 4, 5]];
        let mut samplers = vec![greedy_s(), greedy_s(), greedy_s()];
        let mut bg = CachedBatchGenerator::new(&g, &lm, prompts.len());
        let got = bg
            .generate(
                &mut g,
                &be,
                &lm,
                &prompts,
                &mut samplers,
                &GenerateConfig::new(5),
            )
            .unwrap();
        assert_eq!(g.len(), bg.fixed_len());
        assert_eq!(got.len(), prompts.len());
        for (i, prompt) in prompts.iter().enumerate() {
            assert_eq!(got[i], individual(prompt, 5, 64), "prompt {i}");
        }
    }

    #[test]
    fn batch_generator_stops_at_max_seq_and_is_reusable() {
        let (mut g, be, lm, _) = setup(5);
        let prompts: Vec<&[u32]> = vec![&[1, 2, 3], &[4, 5, 6]];
        let mut bg = CachedBatchGenerator::new(&g, &lm, prompts.len());
        let first = bg
            .generate(
                &mut g,
                &be,
                &lm,
                &prompts,
                &mut [greedy_s(), greedy_s()],
                &GenerateConfig::new(10),
            )
            .unwrap();
        assert!(first.iter().all(|tokens| tokens.len() == 5));
        let second = bg
            .generate(
                &mut g,
                &be,
                &lm,
                &prompts,
                &mut [greedy_s(), greedy_s()],
                &GenerateConfig::new(10),
            )
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(g.len(), bg.fixed_len());
    }

    #[test]
    fn batch_generator_invalid_inputs() {
        let (mut g, be, lm, _) = setup(5);
        let mut bg = CachedBatchGenerator::new(&g, &lm, 2);
        let c = GenerateConfig::new(2);
        assert!(bg.generate(&mut g, &be, &lm, &[], &mut [], &c).is_err());
        assert!(bg
            .generate(&mut g, &be, &lm, &[&[1]], &mut [greedy_s()], &c)
            .is_ok());
        assert!(bg
            .generate(&mut g, &be, &lm, &[&[1], &[2]], &mut [greedy_s()], &c)
            .is_err());
        assert!(bg
            .generate(
                &mut g,
                &be,
                &lm,
                &[&[1], &[V as u32]],
                &mut [greedy_s(), greedy_s()],
                &c
            )
            .is_err());
        assert!(bg
            .generate(
                &mut g,
                &be,
                &lm,
                &[&[1], &[2]],
                &mut [greedy_s(), greedy_s()],
                &GenerateConfig::new(0)
            )
            .is_err());
    }

    #[test]
    fn cached_matches_uncached_greedy() {
        for (n, seq) in [(1, 64), (6, 64), (12, 64), (10, 5)] {
            let (mut g, be, lm, mut gen) = setup(seq);
            let plain = gen
                .generate(
                    &mut g,
                    &be,
                    &lm,
                    &[1, 2, 3],
                    &mut greedy_s(),
                    &GenerateConfig::new(n),
                )
                .unwrap();
            assert_eq!(cached_run(n, seq, greedy_s()), plain);
        }
    }

    #[test]
    fn cached_length_prompt_and_determinism() {
        let out = cached_run(5, 64, greedy_s());
        assert_eq!(out.len(), 8);
        assert_eq!(&out[..3], &[1, 2, 3]);
        assert!(out.iter().all(|&t| (t as usize) < V));
        assert_eq!(out, cached_run(5, 64, greedy_s()));
        assert_eq!(
            cached_run(6, 64, random_s(42)),
            cached_run(6, 64, random_s(42))
        );
        assert_eq!(cached_run(10, 5, greedy_s()).len(), 5);
    }

    #[test]
    fn cached_reusable_and_eos() {
        let (mut g, be, lm, _) = setup(64);
        let mut cg = CachedGenerator::new(&g, &lm);
        let c = GenerateConfig::new(4);
        let a = cg
            .generate(&mut g, &be, &lm, &[1, 2, 3], &mut greedy_s(), &c)
            .unwrap();
        let b = cg
            .generate(&mut g, &be, &lm, &[1, 2, 3], &mut greedy_s(), &c)
            .unwrap();
        assert_eq!(a, b);
        let e = GenerateConfig {
            eos_token: Some(a[3]),
            ..GenerateConfig::new(4)
        };
        let out = cg
            .generate(&mut g, &be, &lm, &[1, 2, 3], &mut greedy_s(), &e)
            .unwrap();
        assert_eq!(out, a[..4].to_vec());
        assert!(cg
            .generate(&mut g, &be, &lm, &[], &mut greedy_s(), &c)
            .is_err());
    }

    #[test]
    fn stream_callback_matches_generate() {
        let (mut g, be, lm, _) = setup(64);
        let mut cg = CachedGenerator::new(&g, &lm);
        let c = GenerateConfig::new(5);
        let plain = cg
            .generate(&mut g, &be, &lm, &[1, 2, 3], &mut greedy_s(), &c)
            .unwrap();
        let mut seen = Vec::new();
        let out = cg
            .generate_stream(&mut g, &be, &lm, &[1, 2, 3], &mut greedy_s(), &c, |t| {
                seen.push(t);
                Ok(())
            })
            .unwrap();
        assert_eq!(out, plain);
        assert_eq!(seen.len(), 5);
        assert_eq!(seen, plain[3..].to_vec());
        // eos は含めて 1 回通知され、そこで止まる。
        let e = GenerateConfig {
            eos_token: Some(plain[4]),
            ..GenerateConfig::new(5)
        };
        let mut seen = Vec::new();
        cg.generate_stream(&mut g, &be, &lm, &[1, 2, 3], &mut greedy_s(), &e, |t| {
            seen.push(t);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen.last(), Some(&plain[4]));
        assert!(seen.len() <= 2);
    }

    #[test]
    fn stream_callback_error_aborts() {
        let (mut g, be, lm, _) = setup(64);
        let mut cg = CachedGenerator::new(&g, &lm);
        let mut n = 0;
        let r = cg.generate_stream(
            &mut g,
            &be,
            &lm,
            &[1, 2, 3],
            &mut greedy_s(),
            &GenerateConfig::new(5),
            |_| {
                n += 1;
                Err(Error::invalid_argument("stop"))
            },
        );
        assert!(r.is_err());
        assert_eq!(n, 1);
    }
}
