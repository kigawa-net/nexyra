//! 自己回帰生成（KV cache なし。毎ステップ系列全体を再計算する）。

use nexyra_autograd::Graph;
use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_lm::{KvCachePool, LmBatchCache, LmCache, PrefixCache, TransformerLm};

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

/// バッチ推論に投入する 1 リクエスト。
#[derive(Debug, Clone)]
pub struct BatchRequest {
    /// 呼び出し側の識別子。
    pub id: u64,
    /// プロンプト。
    pub prompt: Vec<u32>,
    /// 系列ごとのサンプラ。
    pub sampler: Sampler,
    /// 生成する最大トークン数（プロンプトを含まない）。
    pub max_new_tokens: usize,
    /// 終端トークン。
    pub eos_token: Option<u32>,
    /// eos で止めるか。
    pub stop_on_eos: bool,
    /// 受付の優先度（大きいほど先に受付。既定 0）。
    pub priority: u8,
    /// 待ち行列で待てるステップ数の上限（既定 `None` は無制限）。
    ///
    /// `step` を呼ぶたびに待ち行列の年齢が増え、超えたリクエストは
    /// [`BatchEvent::Expired`] で落とす。キューがあふれたときの早めの失敗に使う。
    pub deadline_steps: Option<u32>,
}

impl BatchRequest {
    /// eos なし・`max_new_tokens` 指定・優先度 0 で作る。
    pub fn new(id: u64, prompt: Vec<u32>, sampler: Sampler, max_new_tokens: usize) -> Self {
        Self {
            id,
            prompt,
            sampler,
            max_new_tokens,
            eos_token: None,
            stop_on_eos: true,
            priority: 0,
            deadline_steps: None,
        }
    }

    /// 受け付けの優先度を設定する。
    pub fn with_priority(mut self, priority: u8) -> Self {
        self.priority = priority;
        self
    }

    /// 待ち行列で待てるステップ数の上限を設定する。
    pub fn with_deadline_steps(mut self, steps: u32) -> Self {
        self.deadline_steps = Some(steps);
        self
    }
}

/// バッチ実行の 1 ステップで起きたこと。
#[derive(Debug, Clone, PartialEq)]
pub enum BatchEvent {
    /// 系列 `id` がトークンを 1 個生成した。
    Token {
        /// リクエスト ID。
        id: u64,
        /// 生成したトークン。
        token: u32,
    },
    /// 系列 `id` が完了した。`tokens` はプロンプトを含む全トークン。
    Finished {
        /// リクエスト ID。
        id: u64,
        /// プロンプトを含む全トークン。
        tokens: Vec<u32>,
    },
    /// 系列 `id` が待ち行列で期限切れになり、生成せずに落ちた。
    Expired {
        /// リクエスト ID。
        id: u64,
        /// 待ったステップ数。
        waited: u32,
    },
}

#[derive(Debug, Clone)]
struct Active {
    id: u64,
    /// 元のプロンプト（prefix キャッシュへの保存に使う）。
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    sampler: Sampler,
    logits: Vec<f32>,
    generated: usize,
    max_new: usize,
    eos: Option<u32>,
    stop_on_eos: bool,
}

/// まだ受付していないリクエストと、待ったステップ数（エージング用）。
#[derive(Debug, Clone)]
struct Pending {
    request: BatchRequest,
    waited: u32,
}

impl Pending {
    /// エージング込みの実効優先度。待つほど上がるので低優先度も飢えない。
    fn effective_priority(&self) -> u32 {
        u32::from(self.request.priority).saturating_add(self.waited)
    }
}

/// プロンプトを prefill 中のリクエスト。
#[derive(Debug)]
struct Prefill {
    id: u64,
    prompt: Vec<u32>,
    cache: LmCache,
    /// 次に処理するプロンプト位置。
    pos: usize,
    sampler: Sampler,
    max_new: usize,
    eos: Option<u32>,
    stop_on_eos: bool,
}

/// 途中でリクエストを追加できる簡易 continuous batching 実行器。
///
/// `step` の境界で待ち行列から受付し、系列ごとに 1 トークンずつ進める。
/// 完了した系列は cache から取り除き、空いた枠に次のリクエストを入れる。
/// 完了系列の KV cache は [`KvCachePool`] に戻して再利用する。
pub struct BatchRunner {
    fixed_len: usize,
    max_batch: usize,
    vocab_size: usize,
    max_seq_len: usize,
    pending: std::collections::VecDeque<Pending>,
    active: Vec<Active>,
    prefilling: Vec<Prefill>,
    cache: LmBatchCache,
    pool: KvCachePool,
    prefix: PrefixCache,
    /// 1 ステップで prefill するトークン数の上限。0 は無制限。
    max_prefill_tokens: usize,
    /// active + prefill 中の系列が保持する KV cache トークン数の合計上限。
    /// 0 は無制限。受付時に見積もり、超えるリクエストは次のステップへ回す。
    max_batch_tokens: usize,
}

impl BatchRunner {
    /// 空の実行器を作る。`max_batch` は同時に走らせる系列数の上限。
    ///
    /// prefix キャッシュは無効で、prefill は 1 ステップで完了させる。共有 prefix や
    /// prefill の分割を使うには [`BatchRunner::with_prefix_cache`] または
    /// [`BatchRunner::with_limits`] を使う。
    pub fn new(graph: &Graph, lm: &TransformerLm, max_batch: usize) -> Result<Self> {
        Self::with_prefix_cache(graph, lm, max_batch, 0)
    }

    /// prefix キャッシュを `max_prefix_entries` 件保持する実行器を作る。
    pub fn with_prefix_cache(
        graph: &Graph,
        lm: &TransformerLm,
        max_batch: usize,
        max_prefix_entries: usize,
    ) -> Result<Self> {
        Self::with_limits(graph, lm, max_batch, max_prefix_entries, 0)
    }

    /// prefix キャッシュと prefill の分割を指定して実行器を作る。
    ///
    /// `max_prefill_tokens` は 1 ステップで処理するプロンプトトークン数の上限。
    /// 0 なら無制限（プロンプトを 1 ステップで prefill する）。長いプロンプトで
    /// 他の系列のデコードを止めないようにするには小さめの値を指定する。
    /// バッチトークンの上限は無制限。制限するには [`BatchRunner::with_budget`] を使う。
    pub fn with_limits(
        graph: &Graph,
        lm: &TransformerLm,
        max_batch: usize,
        max_prefix_entries: usize,
        max_prefill_tokens: usize,
    ) -> Result<Self> {
        Self::with_budget(
            graph,
            lm,
            max_batch,
            max_prefix_entries,
            max_prefill_tokens,
            0,
        )
    }

    /// prefix キャッシュ・prefill の分割・バッチトークンの上限を指定して作る。
    ///
    /// `max_batch_tokens` は実行中の系列が保持してよい KV cache トークン数の合計。
    /// 受付時に「現在の合計 + プロンプト長 + `max_new_tokens`」で見積もり、超える
    /// リクエストは待ち行列に残す。0 なら無制限。prefill 中にプロンプトが伸びても
    /// 実際の使用量は上限を超えうるが、受付を絞ることで急増を防ぐ。
    pub fn with_budget(
        graph: &Graph,
        lm: &TransformerLm,
        max_batch: usize,
        max_prefix_entries: usize,
        max_prefill_tokens: usize,
        max_batch_tokens: usize,
    ) -> Result<Self> {
        if max_batch == 0 {
            return Err(Error::invalid_argument(
                "BatchRunner: max_batch must be > 0",
            ));
        }
        let cfg = lm.config();
        Ok(Self {
            fixed_len: graph.len(),
            max_batch,
            vocab_size: cfg.vocab_size,
            max_seq_len: cfg.max_seq_len,
            pending: std::collections::VecDeque::new(),
            active: Vec::new(),
            prefilling: Vec::new(),
            cache: lm.new_batch_cache(0),
            pool: KvCachePool::new(max_batch),
            prefix: PrefixCache::new(max_prefix_entries),
            max_prefill_tokens,
            max_batch_tokens,
        })
    }

    /// 記録済みのパラメータ葉の数。
    pub fn fixed_len(&self) -> usize {
        self.fixed_len
    }

    /// 同時実行数の上限。
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// 実行中の系列数。
    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    /// prefill 中の系列数。
    pub fn prefilling_len(&self) -> usize {
        self.prefilling.len()
    }

    /// 1 ステップで prefill するトークン数の上限（0 は無制限）。
    pub fn max_prefill_tokens(&self) -> usize {
        self.max_prefill_tokens
    }

    /// バッチ全体で保持してよい KV cache トークン数の上限（0 は無制限）。
    pub fn max_batch_tokens(&self) -> usize {
        self.max_batch_tokens
    }

    /// prefix キャッシュに加えて、K/V のバイト上限も指定して作る。
    ///
    /// `max_prefix_bytes` は prefix キャッシュが保持する K/V の合計バイト数の上限。
    /// 0 ならバイト数では制限しない。長いプロンプトを多く保持してメモリが膨らむ
    /// のを防ぐにはこれを指定する。
    pub fn with_prefix_bytes(
        graph: &Graph,
        lm: &TransformerLm,
        max_batch: usize,
        max_prefix_entries: usize,
        max_prefix_bytes: usize,
        max_prefill_tokens: usize,
        max_batch_tokens: usize,
    ) -> Result<Self> {
        let mut runner = Self::with_budget(
            graph,
            lm,
            max_batch,
            max_prefix_entries,
            max_prefill_tokens,
            max_batch_tokens,
        )?;
        runner.prefix = PrefixCache::with_bytes_budget(max_prefix_entries, max_prefix_bytes);
        Ok(runner)
    }

    /// 実行中・prefill 中の系列が保持する KV cache トークン数の合計。
    pub fn batch_tokens(&self) -> usize {
        let active: usize = self
            .active
            .iter()
            .map(|sequence| sequence.prompt.len() + sequence.generated)
            .sum();
        let prefilling: usize = self.prefilling.iter().map(|p| p.prompt.len()).sum();
        active + prefilling
    }

    /// 待ち行列の長さ。
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// 実行中・prefill 中・待ちがすべて無いか。
    pub fn is_idle(&self) -> bool {
        self.active.is_empty() && self.prefilling.is_empty() && self.pending.is_empty()
    }

    /// 完了系列の KV cache を再利用するプール。
    pub fn cache_pool(&self) -> &KvCachePool {
        &self.pool
    }

    /// プロンプトの prefix を再利用するキャッシュ。
    pub fn prefix_cache(&self) -> &PrefixCache {
        &self.prefix
    }

    /// prefix キャッシュが保持してよいバイト数の上限（0 は無制限）。
    pub fn max_prefix_bytes(&self) -> usize {
        self.prefix.max_bytes()
    }

    /// 指定した ID の待機中・実行中のリクエストを取り消し、取り消した数を返す。
    ///
    /// 実行中の系列は cache からも取り除いてプールへ戻す。残りの系列の logits は
    /// そのまま使い、この時点では forward を進めない。存在しない ID は無視する。
    pub fn cancel(&mut self, ids: &[u64]) -> usize {
        if ids.is_empty() {
            return 0;
        }
        let before = self.pending.len();
        self.pending
            .retain(|pending| !ids.contains(&pending.request.id));
        let mut cancelled = before - self.pending.len();

        let mut kept_prefill = Vec::with_capacity(self.prefilling.len());
        for prefill in self.prefilling.drain(..) {
            if ids.contains(&prefill.id) {
                cancelled += 1;
                self.pool.give(prefill.cache.layers);
            } else {
                kept_prefill.push(prefill);
            }
        }
        self.prefilling = kept_prefill;

        let mut keep = Vec::new();
        for (pos, sequence) in self.active.iter().enumerate() {
            if ids.contains(&sequence.id) {
                cancelled += 1;
            } else {
                keep.push(pos);
            }
        }
        if keep.len() != self.active.len() {
            self.store_and_drop_removed(&keep);
            let old = std::mem::take(&mut self.active);
            let mut slots: Vec<Option<Active>> = old.into_iter().map(Some).collect();
            self.active = keep.iter().filter_map(|&pos| slots[pos].take()).collect();
        }
        cancelled
    }

    /// 残す系列だけを cache に詰め、取り除いた系列の cache を prefix キャッシュへ
    /// 保存する（保存しなかった分はプールへ戻す）。
    fn store_and_drop_removed(&mut self, keep: &[usize]) {
        let removed = self.cache.keep_and_collect_removed(keep);
        if removed.is_empty() {
            return;
        }
        let prompts: Vec<Vec<u32>> = self
            .active
            .iter()
            .enumerate()
            .filter(|(pos, _)| !keep.contains(pos))
            .map(|(_, sequence)| sequence.prompt.clone())
            .collect();
        for (cache, prompt) in removed.into_iter().zip(prompts) {
            if let Some(unused) = self.prefix.insert(prompt, cache) {
                self.pool.give(unused.layers);
            }
        }
    }

    /// 次に受付ける待機リクエストの位置。実効優先度が最大で、同値なら古い順。
    fn next_pending(&self) -> Option<usize> {
        self.pending
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                a.effective_priority()
                    .cmp(&b.effective_priority())
                    .then_with(|| ib.cmp(ia))
            })
            .map(|(i, _)| i)
    }

    /// トークン予算に収まる待機リクエストのうち、最も優先度が高いものの位置。
    ///
    /// `allow_oversize` が真なら予算を無視する（何も実行していないときに 1 本だけ
    /// 通し、大きなリクエストが永久に待たされるのを防ぐ）。
    fn next_fitting_pending(&self, allow_oversize: bool) -> Option<usize> {
        if self.max_batch_tokens == 0 || allow_oversize {
            return self.next_pending();
        }
        let used = self.batch_tokens();
        self.pending
            .iter()
            .enumerate()
            .filter(|(_, pending)| {
                used + pending.request.prompt.len() + pending.request.max_new_tokens
                    <= self.max_batch_tokens
            })
            .max_by(|(ia, a), (ib, b)| {
                a.effective_priority()
                    .cmp(&b.effective_priority())
                    .then_with(|| ib.cmp(ia))
            })
            .map(|(i, _)| i)
    }

    /// リクエストを待ち行列に積む。入力の妥当性はここで検査する。
    pub fn submit(&mut self, request: BatchRequest) -> Result<()> {
        if request.prompt.is_empty() || request.prompt.len() > self.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "BatchRunner: prompt length {} must be in 1..={}",
                request.prompt.len(),
                self.max_seq_len
            )));
        }
        if request.max_new_tokens == 0 {
            return Err(Error::invalid_argument(
                "BatchRunner: max_new_tokens must be > 0",
            ));
        }
        if let Some(&t) = request
            .prompt
            .iter()
            .find(|&&t| t as usize >= self.vocab_size)
        {
            return Err(Error::invalid_argument(format!(
                "BatchRunner: prompt token {t} >= vocab_size {}",
                self.vocab_size
            )));
        }
        self.pending.push_back(Pending { request, waited: 0 });
        Ok(())
    }

    /// 空き枠（active + prefill 中 < `max_batch`）に待ち行列から詰める。
    ///
    /// 待ち行列の年齢を進め、期限を超えたリクエストを落とす。
    ///
    /// 落としたものは [`BatchEvent::Expired`] として返す。期限切れの分だけ cache を
    /// 確保していないので、ここでは何も返却しない。
    fn expire_pending(&mut self) -> Vec<BatchEvent> {
        let mut expired = Vec::new();
        let mut kept = Vec::with_capacity(self.pending.len());
        for pending in self.pending.drain(..) {
            let waited = pending.waited.saturating_add(1);
            match pending.request.deadline_steps {
                Some(limit) if waited > limit => expired.push(BatchEvent::Expired {
                    id: pending.request.id,
                    waited,
                }),
                _ => kept.push(Pending {
                    request: pending.request,
                    waited,
                }),
            }
        }
        self.pending = kept.into();
        expired
    }

    /// cache の確保と prefix の取り出しだけを行い、prefill は [`Self::run_prefills`]
    /// で進める。
    fn admit_pending(&mut self, lm: &TransformerLm) {
        while self.active.len() + self.prefilling.len() < self.max_batch {
            let pos = match self
                .next_fitting_pending(self.active.is_empty() && self.prefilling.is_empty())
            {
                Some(pos) => pos,
                None => break,
            };
            let Some(Pending { request, .. }) = self.pending.remove(pos) else {
                break;
            };
            let BatchRequest {
                id,
                prompt,
                sampler,
                max_new_tokens,
                eos_token,
                stop_on_eos,
                ..
            } = request;
            let (cache, start) = match self.prefix.clone_longest(&prompt) {
                Some(mut cached) => {
                    let matched = cached.len();
                    // logits を得るために最後の 1 トークンは必ず prefill する。
                    let start = matched.min(prompt.len() - 1);
                    cached.truncate(start);
                    (cached, start)
                }
                None => (
                    LmCache {
                        layers: self.pool.take(lm),
                        len: 0,
                    },
                    0,
                ),
            };
            self.prefilling.push(Prefill {
                id,
                prompt,
                cache,
                pos: start,
                sampler,
                max_new: max_new_tokens,
                eos: eos_token,
                stop_on_eos,
            });
        }
    }

    /// prefill を 1 ステップ分進め、完了したリクエストを active に移す。
    fn run_prefills(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
    ) -> Result<()> {
        let vocab = self.vocab_size;
        let mut budget = if self.max_prefill_tokens == 0 {
            None
        } else {
            Some(self.max_prefill_tokens)
        };
        let mut i = 0;
        while i < self.prefilling.len() {
            if budget.is_some_and(|b| b == 0) {
                break;
            }
            let start = self.prefilling[i].pos;
            let total = self.prefilling[i].prompt.len();
            let remaining = total - start;
            let take = budget.map_or(remaining, |b| remaining.min(b.max(1)));
            let end = start + take;
            let (node, done) = {
                let prefill = &mut self.prefilling[i];
                graph.truncate(self.fixed_len);
                let node =
                    lm.forward_step(graph, be, &prefill.prompt[start..end], &mut prefill.cache)?;
                prefill.pos = end;
                (node, end == total)
            };
            if let Some(b) = &mut budget {
                *b = b.saturating_sub(take);
            }
            if done {
                let all = graph.value(node)?.to_vec();
                let logits = all[all.len() - vocab..].to_vec();
                let mut prefill = self.prefilling.remove(i);
                prefill.sampler.observe(&prefill.prompt);
                let prompt_len = prefill.prompt.len();
                let tokens = prefill.prompt.clone();
                self.cache.push(prefill.cache.layers, prompt_len)?;
                self.active.push(Active {
                    id: prefill.id,
                    prompt: prefill.prompt,
                    tokens,
                    sampler: prefill.sampler,
                    logits,
                    generated: 0,
                    max_new: prefill.max_new,
                    eos: prefill.eos,
                    stop_on_eos: prefill.stop_on_eos,
                });
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// 空き枠に待ち行列から詰め、全系列を 1 トークンずつ進める。
    pub fn step(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
    ) -> Result<Vec<BatchEvent>> {
        let vocab = self.vocab_size;
        let mut events = self.expire_pending();
        self.admit_pending(lm);
        self.run_prefills(graph, be, lm)?;
        graph.truncate(self.fixed_len);
        if self.active.is_empty() {
            return Ok(events);
        }
        let mut finished = Vec::new();
        let mut keep = Vec::new();
        let mut step_tokens = Vec::new();
        for (pos, sequence) in self.active.iter_mut().enumerate() {
            let full =
                sequence.generated >= sequence.max_new || sequence.tokens.len() >= self.max_seq_len;
            if full {
                finished.push(BatchEvent::Finished {
                    id: sequence.id,
                    tokens: std::mem::take(&mut sequence.tokens),
                });
                continue;
            }
            let next = sequence.sampler.sample(&sequence.logits)?;
            sequence.tokens.push(next);
            sequence.generated += 1;
            events.push(BatchEvent::Token {
                id: sequence.id,
                token: next,
            });
            let stop = sequence.stop_on_eos && sequence.eos == Some(next);
            let full =
                sequence.generated >= sequence.max_new || sequence.tokens.len() >= self.max_seq_len;
            if stop || full {
                finished.push(BatchEvent::Finished {
                    id: sequence.id,
                    tokens: std::mem::take(&mut sequence.tokens),
                });
            } else {
                keep.push(pos);
                step_tokens.push(next);
            }
        }

        if keep.len() != self.active.len() {
            self.store_and_drop_removed(&keep);
            let old = std::mem::take(&mut self.active);
            let mut slots: Vec<Option<Active>> = old.into_iter().map(Some).collect();
            self.active = keep.iter().filter_map(|&pos| slots[pos].take()).collect();
        }
        if !step_tokens.is_empty() {
            graph.truncate(self.fixed_len);
            let node = lm.forward_step_batch(graph, be, &step_tokens, &mut self.cache)?;
            let got = graph.value(node)?.to_vec();
            for (row, sequence) in self.active.iter_mut().enumerate() {
                sequence.logits = got[row * vocab..(row + 1) * vocab].to_vec();
            }
        }
        graph.truncate(self.fixed_len);
        events.extend(finished);
        Ok(events)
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

    use std::collections::BTreeMap;

    /// `BatchRunner` を idle になるまで回し、系列ごとの最終トークン列を集める。
    fn drive(
        runner: &mut BatchRunner,
        g: &mut Graph,
        be: &CpuBackend,
        lm: &TransformerLm,
        mut on_step: impl FnMut(&BatchRunner),
    ) -> BTreeMap<u64, Vec<u32>> {
        let mut finals = BTreeMap::new();
        let mut steps = 0;
        while !runner.is_idle() {
            let events = runner.step(g, be, lm).unwrap();
            for event in events {
                if let BatchEvent::Finished { id, tokens } = event {
                    finals.insert(id, tokens);
                }
            }
            on_step(runner);
            steps += 1;
            assert!(steps < 10_000, "runner did not become idle");
        }
        finals
    }

    fn request(id: u64, prompt: &[u32], max_new: usize) -> BatchRequest {
        BatchRequest::new(id, prompt.to_vec(), greedy_s(), max_new)
    }

    #[test]
    fn batch_runner_matches_individual() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 4).unwrap();
        runner.submit(request(1, &[1], 5)).unwrap();
        runner.submit(request(2, &[1, 2, 3], 5)).unwrap();
        runner.submit(request(3, &[2, 3, 4, 5], 5)).unwrap();
        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals.len(), 3);
        for (id, prompt) in [
            (1u64, &[1u32][..]),
            (2, &[1, 2, 3][..]),
            (3, &[2, 3, 4, 5][..]),
        ] {
            assert_eq!(finals[&id], individual(prompt, 5, 64), "request {id}");
        }
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_adds_requests_midflight() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 2).unwrap();
        runner.submit(request(1, &[1, 2], 8)).unwrap();
        runner.submit(request(2, &[3, 4], 8)).unwrap();
        // 3 ステップ進めてから 3 本目を積む。
        for _ in 0..3 {
            runner.step(&mut g, &be, &lm).unwrap();
            assert!(runner.active_len() <= 2);
        }
        runner.submit(request(3, &[5, 6, 7], 8)).unwrap();
        let finals = drive(&mut runner, &mut g, &be, &lm, |r| {
            assert!(r.active_len() <= 2, "max_batch exceeded");
        });
        assert_eq!(finals.len(), 3);
        for (id, prompt) in [
            (1u64, &[1u32, 2][..]),
            (2, &[3, 4][..]),
            (3, &[5, 6, 7][..]),
        ] {
            assert_eq!(finals[&id], individual(prompt, 8, 64), "request {id}");
        }
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_rejects_invalid_input() {
        let (mut g, _be, lm, _) = setup(8);
        assert!(BatchRunner::new(&g, &lm, 0).is_err());
        let mut runner = BatchRunner::new(&g, &lm, 2).unwrap();
        assert!(runner.submit(request(1, &[], 2)).is_err());
        assert!(runner.submit(request(1, &[1], 0)).is_err());
        assert!(runner.submit(request(1, &[V as u32], 2)).is_err());
        assert!(runner
            .submit(request(1, &[1, 2, 3, 4, 5, 6, 7, 8, 9], 2))
            .is_err());
        assert!(runner.is_idle());

        // max_batch を超えて受付せず、残りは待ち行列に残る。
        for id in 0..3 {
            runner.submit(request(id, &[1], 3)).unwrap();
        }
        runner.step(&mut g, &_be, &lm).unwrap();
        assert_eq!(runner.active_len(), 2);
        assert_eq!(runner.pending_len(), 1);
    }

    #[test]
    fn batch_runner_stops_on_eos() {
        let (mut g, be, lm, _) = setup(64);
        let full = individual(&[1, 2, 3], 5, 64);
        let first = full[3];
        let mut r = BatchRequest::new(7, vec![1, 2, 3], greedy_s(), 5);
        r.eos_token = Some(first);
        r.stop_on_eos = true;
        let mut runner = BatchRunner::new(&g, &lm, 2).unwrap();
        runner.submit(r).unwrap();
        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals[&7], full[..4].to_vec());
    }

    #[test]
    fn batch_runner_empty_step_is_noop() {
        let (mut g, be, lm, _) = setup(8);
        let mut runner = BatchRunner::new(&g, &lm, 2).unwrap();
        assert!(runner.is_idle());
        assert!(runner.step(&mut g, &be, &lm).unwrap().is_empty());
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_reuses_finished_caches() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 1).unwrap();
        runner.submit(request(1, &[1, 2], 1)).unwrap();
        let first = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(runner.cache_pool().free_len(), 1);
        assert_eq!(runner.cache_pool().hits(), 0);

        runner.submit(request(2, &[3, 4], 1)).unwrap();
        let second = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(runner.cache_pool().hits(), 1);
        assert_eq!(second[&2], individual(&[3, 4], 1, 64));
        assert_eq!(g.len(), runner.fixed_len());
        assert_eq!(first.len(), 1);
    }

    #[test]
    fn batch_runner_prefers_higher_priority() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 1).unwrap();
        runner.submit(request(1, &[1], 1)).unwrap();
        runner.submit(request(2, &[2], 2).with_priority(5)).unwrap();
        let events = runner.step(&mut g, &be, &lm).unwrap();
        assert!(events
            .iter()
            .any(|e| matches!(e, BatchEvent::Token { id: 2, .. })));
        assert!(!events
            .iter()
            .any(|e| matches!(e, BatchEvent::Token { id: 1, .. })));
        assert_eq!(runner.pending_len(), 1);

        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals[&1], individual(&[1], 1, 64));
        assert_eq!(finals[&2], individual(&[2], 2, 64));
    }

    #[test]
    fn batch_runner_ages_low_priority() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 1).unwrap();
        runner.submit(request(1, &[1], 1)).unwrap();
        runner.submit(request(2, &[2], 1).with_priority(1)).unwrap();
        // 優先度 1 の 2 が先に受付され、1 は待つ。
        let events = runner.step(&mut g, &be, &lm).unwrap();
        assert!(events
            .iter()
            .any(|e| matches!(e, BatchEvent::Token { id: 2, .. })));
        assert_eq!(runner.pending_len(), 1);

        // 後から同じ優先度 1 の 3 を積んでも、待った 1 が先になる。
        runner.submit(request(3, &[3], 1).with_priority(1)).unwrap();
        let events = runner.step(&mut g, &be, &lm).unwrap();
        assert!(events
            .iter()
            .any(|e| matches!(e, BatchEvent::Token { id: 1, .. })));
        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals[&3], individual(&[3], 1, 64));
    }

    #[test]
    fn batch_runner_chunked_prefill_matches_individual() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::with_limits(&g, &lm, 1, 0, 2).unwrap();
        assert_eq!(runner.max_prefill_tokens(), 2);
        runner.submit(request(1, &[1, 2, 3, 4, 5], 3)).unwrap();
        let events = runner.step(&mut g, &be, &lm).unwrap();
        assert!(events.is_empty());
        assert_eq!(runner.active_len(), 0);
        assert_eq!(runner.prefilling_len(), 1);
        assert!(!runner.is_idle());

        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals[&1], individual(&[1, 2, 3, 4, 5], 3, 64));
        assert_eq!(g.len(), runner.fixed_len());
        assert!(runner.is_idle());
    }

    #[test]
    fn batch_runner_decodes_while_prefill_is_chunked() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::with_limits(&g, &lm, 2, 0, 2).unwrap();
        runner.submit(request(1, &[1], 3)).unwrap();
        runner.submit(request(2, &[2, 3, 4, 5, 6], 2)).unwrap();
        let events = runner.step(&mut g, &be, &lm).unwrap();
        assert!(events
            .iter()
            .any(|e| matches!(e, BatchEvent::Token { id: 1, .. })));
        assert_eq!(runner.active_len(), 1);
        assert_eq!(runner.prefilling_len(), 1);

        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals[&1], individual(&[1], 3, 64));
        assert_eq!(finals[&2], individual(&[2, 3, 4, 5, 6], 2, 64));
    }

    #[test]
    fn batch_runner_cancels_prefilling_request() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::with_limits(&g, &lm, 1, 0, 2).unwrap();
        runner.submit(request(1, &[1, 2, 3, 4], 2)).unwrap();
        runner.step(&mut g, &be, &lm).unwrap();
        assert_eq!(runner.prefilling_len(), 1);
        assert_eq!(runner.cancel(&[1]), 1);
        assert!(runner.is_idle());
        assert_eq!(runner.cache_pool().free_len(), 1);
    }

    #[test]
    fn batch_runner_reuses_shared_prefix_after_divergence() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::with_prefix_cache(&g, &lm, 1, 4).unwrap();
        runner.submit(request(1, &[1, 2, 6, 6], 2)).unwrap();
        let _ = drive(&mut runner, &mut g, &be, &lm, |_| {});
        runner.submit(request(2, &[1, 2, 3], 2)).unwrap();
        let second = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(runner.prefix_cache().hits(), 1);
        assert_eq!(runner.prefix_cache().reused_tokens(), 2);
        assert_eq!(second[&2], individual(&[1, 2, 3], 2, 64));
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_applies_prefix_byte_budget() {
        let (mut g, be, lm, _) = setup(64);
        let budget = 8 * 1024 * 1024;
        let mut runner = BatchRunner::with_prefix_bytes(&g, &lm, 1, 4, budget, 0, 0).unwrap();
        assert_eq!(runner.max_prefix_bytes(), budget);
        assert_eq!(runner.prefix_cache().max_bytes(), budget);
        runner.submit(request(1, &[1, 2, 3], 1)).unwrap();
        let _ = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert!(runner.prefix_cache().bytes() > 0);
        assert!(runner.prefix_cache().bytes() <= budget);

        // 1 件も入らない予算では保持しない。
        let mut tiny = BatchRunner::with_prefix_bytes(&g, &lm, 1, 4, 1, 0, 0).unwrap();
        tiny.submit(request(2, &[1, 2, 3], 1)).unwrap();
        let _ = drive(&mut tiny, &mut g, &be, &lm, |_| {});
        assert_eq!(tiny.prefix_cache().bytes(), 0);
        assert_eq!(tiny.prefix_cache().len(), 0);
    }

    #[test]
    fn batch_runner_expires_stale_pending_requests() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 1).unwrap();
        runner.submit(request(1, &[1], 4)).unwrap();
        runner
            .submit(request(2, &[2], 2).with_deadline_steps(2))
            .unwrap();
        runner.submit(request(3, &[3], 2)).unwrap();

        // 1 ステップ目で 1 が受付され、2 と 3 は待つ（2 の年齢は 1）。
        let events = runner.step(&mut g, &be, &lm).unwrap();
        assert!(events
            .iter()
            .any(|e| matches!(e, BatchEvent::Token { id: 1, .. })));
        assert_eq!(runner.pending_len(), 2);

        // 2 ステップ目で 2 の年齢が 2 になり、期限（2）を超えない。
        runner.step(&mut g, &be, &lm).unwrap();
        assert_eq!(runner.pending_len(), 2);

        // 3 ステップ目で 2 の年齢が 3 になり、期限切れで落ちる。
        let events = runner.step(&mut g, &be, &lm).unwrap();
        let expired: Vec<u64> = events
            .iter()
            .filter_map(|e| match e {
                BatchEvent::Expired { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(expired, vec![2]);
        assert_eq!(runner.pending_len(), 1);

        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals.len(), 2);
        assert_eq!(finals[&1], individual(&[1], 4, 64));
        assert_eq!(finals[&3], individual(&[3], 2, 64));
        assert!(!finals.contains_key(&2));
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_expiry_does_not_leak_events_on_idle() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 4).unwrap();
        runner
            .submit(request(1, &[1], 1).with_deadline_steps(0))
            .unwrap();
        // 1 ステップ目の時点で年齢 1 > 0 なので、受付前に落ちる。
        let events = runner.step(&mut g, &be, &lm).unwrap();
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            BatchEvent::Expired { id: 1, waited: 1 }
        ));
        assert!(runner.is_idle());
    }

    #[test]
    fn batch_runner_respects_the_token_budget() {
        let (mut g, be, lm, _) = setup(32);
        // 1 系列あたり最大 10 トークン（プロンプト 5 + 生成 5）が 2 本まで。
        let mut runner = BatchRunner::with_budget(&g, &lm, 4, 0, 0, 15).unwrap();
        assert_eq!(runner.max_batch_tokens(), 15);
        runner.submit(request(1, &[1, 2, 3, 4, 5], 5)).unwrap();
        runner.submit(request(2, &[1, 2, 3, 4, 6], 5)).unwrap();
        runner.submit(request(3, &[1, 2, 3, 4, 7], 5)).unwrap();

        let events = runner.step(&mut g, &be, &lm).unwrap();
        let admitted = events
            .iter()
            .filter(|e| matches!(e, BatchEvent::Token { .. }))
            .count();
        assert_eq!(admitted, 2);
        // 受付後に 1 トークン生成済み（見積もりはプロンプト + max_new）。
        assert_eq!(runner.batch_tokens(), 12);
        assert_eq!(runner.pending_len(), 1);

        // 予算に収まらない 3 本目は、完了後に余裕ができれば受付される。
        let mut all = events;
        let mut steps = 0;
        while !runner.is_idle() {
            all.extend(runner.step(&mut g, &be, &lm).unwrap());
            steps += 1;
            assert!(steps < 10_000);
        }
        let finished: Vec<u64> = all
            .iter()
            .filter_map(|e| match e {
                BatchEvent::Finished { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(finished.len(), 3);
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_token_budget_does_not_starve_a_large_request() {
        let (mut g, be, lm, _) = setup(32);
        // 上限 10 に対し、プロンプト 5 + 生成 10 = 15 の 1 本だけを積む。
        let mut runner = BatchRunner::with_budget(&g, &lm, 4, 0, 0, 10).unwrap();
        runner.submit(request(1, &[1, 2, 3, 4, 5], 10)).unwrap();
        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals[&1], individual(&[1, 2, 3, 4, 5], 10, 32));
    }

    #[test]
    fn batch_runner_reuses_prompt_prefix() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::with_prefix_cache(&g, &lm, 1, 4).unwrap();
        runner.submit(request(1, &[1, 2, 3], 2)).unwrap();
        let first = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(first[&1], individual(&[1, 2, 3], 2, 64));
        assert_eq!(runner.prefix_cache().len(), 1);
        assert_eq!(runner.prefix_cache().hits(), 0);

        // 同じ prefix を持つ長いプロンプトは、残りだけ prefill して生成する。
        runner.submit(request(2, &[1, 2, 3, 4], 2)).unwrap();
        let second = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(runner.prefix_cache().hits(), 1);
        assert_eq!(second[&2], individual(&[1, 2, 3, 4], 2, 64));
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_shares_prefix_between_concurrent_requests() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::with_prefix_cache(&g, &lm, 2, 4).unwrap();
        runner.submit(request(1, &[1, 2, 3], 2)).unwrap();
        let first = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(first[&1], individual(&[1, 2, 3], 2, 64));
        assert_eq!(runner.prefix_cache().len(), 1);

        // 同じ prefix を持つ 2 本を同時に投げても、どちらも prefix を再利用する。
        // 取り出しが破壊的だと 2 本目がミスする。
        runner.submit(request(2, &[1, 2, 3, 4], 2)).unwrap();
        runner.submit(request(3, &[1, 2, 3, 5], 2)).unwrap();
        let both = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(runner.prefix_cache().hits(), 2);
        assert_eq!(runner.prefix_cache().reused_tokens(), 6);
        assert_eq!(both[&2], individual(&[1, 2, 3, 4], 2, 64));
        assert_eq!(both[&3], individual(&[1, 2, 3, 5], 2, 64));
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_reuses_a_full_prompt() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::with_prefix_cache(&g, &lm, 1, 2).unwrap();
        runner.submit(request(1, &[1, 2, 3], 3)).unwrap();
        let first = drive(&mut runner, &mut g, &be, &lm, |_| {});
        runner.submit(request(2, &[1, 2, 3], 3)).unwrap();
        let second = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(runner.prefix_cache().hits(), 1);
        assert_eq!(first[&1], second[&2]);
        assert_eq!(second[&2], individual(&[1, 2, 3], 3, 64));
        assert_eq!(g.len(), runner.fixed_len());
    }

    #[test]
    fn batch_runner_cancels_active_and_pending() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 2).unwrap();
        runner.submit(request(1, &[1, 2], 5)).unwrap();
        runner.submit(request(2, &[3, 4], 5)).unwrap();
        runner.submit(request(3, &[5, 6], 5)).unwrap();
        runner.step(&mut g, &be, &lm).unwrap();
        assert_eq!(runner.active_len(), 2);
        assert_eq!(runner.pending_len(), 1);

        // 実行中の 1 を取り消すと、cache は 2 だけに詰められてプールへ戻る。
        assert_eq!(runner.cancel(&[1]), 1);
        assert_eq!(runner.active_len(), 1);
        assert_eq!(runner.pending_len(), 1);
        assert_eq!(runner.cache_pool().free_len(), 1);
        assert_eq!(runner.cancel(&[3]), 1);
        assert_eq!(runner.pending_len(), 0);
        assert_eq!(runner.cancel(&[99]), 0);

        // 残った 2 はそのまま最後まで生成できる。
        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals.len(), 1);
        assert_eq!(finals[&2], individual(&[3, 4], 5, 64));
        assert_eq!(g.len(), runner.fixed_len());
        assert!(runner.is_idle());
    }

    #[test]
    fn batch_runner_cancel_all_frees_the_batch() {
        let (mut g, be, lm, _) = setup(64);
        let mut runner = BatchRunner::new(&g, &lm, 2).unwrap();
        runner.submit(request(1, &[1], 5)).unwrap();
        runner.submit(request(2, &[2], 5)).unwrap();
        runner.step(&mut g, &be, &lm).unwrap();
        assert_eq!(runner.cancel(&[1, 2]), 2);
        assert!(runner.is_idle());
        assert_eq!(runner.cache_pool().free_len(), 2);

        // 空になった後も新しいリクエストを受け付けられる。
        runner.submit(request(4, &[3], 4)).unwrap();
        let finals = drive(&mut runner, &mut g, &be, &lm, |_| {});
        assert_eq!(finals[&4], individual(&[3], 4, 64));
        assert_eq!(g.len(), runner.fixed_len());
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
