//! AdamW 学習ループとチェックポイント連携。

use nexyra_autograd::Graph;
use nexyra_checkpoint::Checkpoint;
use nexyra_collective::{all_reduce_sum, RingLink};
use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_lm::TransformerLm;
use nexyra_optimizer::{clip_grad_norm, AdamW, LrSchedule, Optimizer};
use nexyra_storage::Store;

use crate::dataset::TokenDataset;
use crate::distributed::{all_reduce_gradients, broadcast_checkpoint_bytes};

/// 学習設定。
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// 系列長（入力 token 数）。
    pub seq_len: usize,
    /// バッチあたりのサンプル数。
    pub batch_size: usize,
    /// 総ステップ数。
    pub steps: usize,
    /// AdamW の学習率。
    pub learning_rate: f32,
    /// シャッフル用シード。
    pub seed: u64,
    /// `Some(n)` なら [`Trainer::run_with_checkpoint`] が `n` ステップごとに保存する。
    pub checkpoint_every: Option<usize>,
    /// 学習率スケジュール。`learning_rate` がピーク（base）値。
    pub schedule: LrSchedule,
    /// `Some(n)` なら各ステップで勾配の全体 L2 ノルムを `n` 以下にクリップする。
    pub max_grad_norm: Option<f32>,
}

impl TrainConfig {
    /// 0 値（`checkpoint_every = Some(0)` を含む）や非有限・負の学習率を拒否する。
    pub fn validate(&self) -> Result<()> {
        let zero = |name: &str| Error::invalid_argument(format!("TrainConfig: {name} must be > 0"));
        if self.seq_len == 0 {
            return Err(zero("seq_len"));
        }
        if self.batch_size == 0 {
            return Err(zero("batch_size"));
        }
        if self.steps == 0 {
            return Err(zero("steps"));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::invalid_argument(
                "TrainConfig: learning_rate must be finite and > 0",
            ));
        }
        if self.checkpoint_every == Some(0) {
            return Err(zero("checkpoint_every"));
        }
        self.schedule.validate()?;
        if let Some(n) = self.max_grad_norm {
            if !n.is_finite() || n <= 0.0 {
                return Err(Error::invalid_argument(
                    "TrainConfig: max_grad_norm must be finite and > 0",
                ));
            }
        }
        Ok(())
    }
}

/// 学習の経過。
#[derive(Debug, Clone, PartialEq)]
pub struct TrainReport {
    /// 実行したステップ数。
    pub steps: usize,
    /// 最初のステップの損失（更新前）。
    pub initial_loss: f32,
    /// 最後のステップの損失。
    pub final_loss: f32,
    /// 各ステップの損失（更新前の値）。
    pub losses: Vec<f32>,
    /// 各ステップで optimizer に適用した学習率。
    pub learning_rates: Vec<f32>,
    /// `(ステップ, 検証損失)`。検証なしの [`Trainer::run`] では空。
    pub val_losses: Vec<(usize, f32)>,
}

/// 検証の設定。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationConfig {
    /// 何ステップごとに検証するか（最終ステップでは常に検証する）。0 は不可。
    pub every: usize,
}

impl ValidationConfig {
    /// `every == 0` を `Error::InvalidArgument` として拒否する。
    pub fn validate(&self) -> Result<()> {
        if self.every == 0 {
            return Err(Error::invalid_argument(
                "ValidationConfig: every must be > 0",
            ));
        }
        Ok(())
    }
}

/// 評価結果。
#[derive(Debug, Clone, PartialEq)]
pub struct EvalReport {
    /// 全トークン平均の cross entropy。
    pub loss: f32,
    /// 評価したトークン数。
    pub tokens: usize,
}

/// AdamW による学習ループ。
#[derive(Debug, Clone)]
pub struct Trainer {
    config: TrainConfig,
    optimizer: AdamW,
    dropout: f32,
}

impl Trainer {
    /// 設定を検証し、既定の beta などで AdamW を作る。
    pub fn new(config: TrainConfig) -> Result<Self> {
        config.validate()?;
        let optimizer = AdamW::with_lr(config.learning_rate)?;
        Ok(Self {
            config,
            optimizer,
            dropout: 0.0,
        })
    }

    /// 学習時の dropout 率を設定する。`[0, 1)` の範囲外はエラー。
    pub fn with_dropout(mut self, p: f32) -> Result<Self> {
        if !(0.0..1.0).contains(&p) {
            return Err(Error::invalid_argument("dropout must be in [0, 1)"));
        }
        self.dropout = p;
        Ok(self)
    }

    /// 設定。
    pub fn config(&self) -> &TrainConfig {
        &self.config
    }

    /// `config.steps` ステップ学習する。
    ///
    /// `fixed_len` は LM 初期化直後の `graph.len()`（パラメータ葉の数）。毎ステップ
    /// `graph.truncate(fixed_len)` で演算ノードを捨てる。バッチ内の全サンプルを flatten して
    /// [`TransformerLm::forward_batch`] を 1 回呼び、損失は **全トークン平均**
    /// （従来は「サンプルごとの平均損失」の平均。全サンプルの系列長が `seq_len` で揃うため
    /// 数値は一致するが、定義はトークン単位の平均になる）。バッチは epoch ごとに [`TokenDataset::batches`] で作り直し、
    /// 使い切ったら次の epoch へ進む。
    pub fn run(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
    ) -> Result<TrainReport> {
        self.run_inner(
            graph,
            be,
            lm,
            dataset,
            fixed_len,
            None,
            None,
            None,
            &mut |_, _, _| Ok(()),
        )
    }

    /// [`Self::run`] と同じ学習をしつつ、`val` があれば検証損失を測る。
    ///
    /// `validation` が `Some` なら `every` ステップごと、さらに最終ステップで必ず
    /// [`Self::evaluate`] する（`None` なら最終ステップのみ）。測るたびに
    /// `on_eval(step, graph, val_loss)` を呼ぶ（`step` は 1 始まり。ベスト保存などは
    /// 呼び出し側）。結果は [`TrainReport::val_losses`] にも入る。`val` が `None` で
    /// `validation` が `Some` のとき、`every == 0` のとき、`val` が `seq_len + 1`
    /// token 未満のときは、学習前に `Error::InvalidArgument`。
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_validation(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        train: &TokenDataset,
        val: Option<&TokenDataset>,
        fixed_len: usize,
        validation: Option<&ValidationConfig>,
        mut on_eval: impl FnMut(usize, &Graph, f32) -> Result<()>,
    ) -> Result<TrainReport> {
        if let Some(v) = validation {
            v.validate()?;
            if val.is_none() {
                return Err(Error::invalid_argument(
                    "validation config given without a validation dataset",
                ));
            }
        }
        if let Some(v) = val {
            // 短すぎる検証データは学習を始める前に弾く。
            v.windows(self.config.seq_len)?;
        }
        self.run_inner(
            graph,
            be,
            lm,
            train,
            fixed_len,
            None,
            val,
            validation,
            &mut on_eval,
        )
    }

    /// `dataset` の全窓（[`TokenDataset::windows`]）の損失を、全トークン平均で返す。
    ///
    /// backward も optimizer の更新もしない。`graph.truncate(fixed_len)` を前後で行い、
    /// パラメータ葉と勾配は変更しない。メモリのため窓は `batch_size` 個ずつ
    /// [`TransformerLm::forward_batch`] に流し、窓数で重み付けして平均する
    /// （全窓の長さが `seq_len` で等しいのでトークン平均と一致する）。
    /// `dataset` が `seq_len + 1` token 未満なら `Error::InvalidArgument`。
    pub fn evaluate(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
    ) -> Result<f32> {
        Ok(self
            .evaluate_report(graph, be, lm, dataset, fixed_len)?
            .loss)
    }

    /// [`Self::evaluate`] と同じ処理で、評価した token 数も返す。
    pub fn evaluate_report(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
    ) -> Result<EvalReport> {
        let windows = dataset.windows(self.config.seq_len)?;
        let seq = self.config.seq_len;
        let mut sum = 0f64;
        let mut tokens_total = 0usize;
        graph.truncate(fixed_len);
        for chunk in windows.chunks(self.config.batch_size) {
            let mut tokens = Vec::with_capacity(chunk.len() * seq);
            let mut targets = Vec::with_capacity(chunk.len() * seq);
            for (input, target) in chunk {
                tokens.extend_from_slice(input);
                targets.extend_from_slice(target);
            }
            let result = (|| {
                let logits = lm.forward_batch(graph, be, &tokens, chunk.len(), seq)?;
                let mean = graph.cross_entropy(be, logits, &targets)?;
                Ok::<f32, Error>(graph.value(mean)?.to_vec()[0])
            })();
            graph.truncate(fixed_len);
            let loss = result?;
            sum += f64::from(loss) * targets.len() as f64;
            tokens_total += targets.len();
        }
        Ok(EvalReport {
            loss: (sum / tokens_total as f64) as f32,
            tokens: tokens_total,
        })
    }

    /// シャードごとの検証損失を、全ランクでトークン数による重み付き平均にする。
    ///
    /// 各ランクは自分の `dataset` を [`Self::evaluate_report`] で評価し、
    /// `(loss * tokens, tokens)` を全ランクで合計する。`world == 1` はローカル評価と
    /// 同じ値になる。`world == 0` / `rank >= world` / 合計トークン数 0 はエラー。
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_distributed(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
        link: &mut impl RingLink,
        rank: usize,
        world: usize,
    ) -> Result<f32> {
        if world == 0 {
            return Err(Error::invalid_argument(
                "evaluate_distributed: world must be > 0",
            ));
        }
        if rank >= world {
            return Err(Error::invalid_argument(format!(
                "evaluate_distributed: rank {rank} is outside world {world}"
            )));
        }
        let report = self.evaluate_report(graph, be, lm, dataset, fixed_len)?;
        let mut flat = [report.loss * report.tokens as f32, report.tokens as f32];
        all_reduce_sum(link, rank, world, &mut flat)?;
        if !flat[1].is_finite() || flat[1] <= 0.0 {
            return Err(Error::invalid_argument(
                "evaluate_distributed: no tokens to average",
            ));
        }
        Ok(flat[0] / flat[1])
    }

    /// [`Self::run`] に加え、`checkpoint_every` ステップごと（と最終ステップ後）に
    /// `target = (store, key)` へ保存する。`checkpoint_every` が `None` なら最後のみ。
    pub fn run_with_checkpoint(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
        target: (&dyn Store, &str),
    ) -> Result<TrainReport> {
        self.run_inner(
            graph,
            be,
            lm,
            dataset,
            fixed_len,
            Some(target),
            None,
            None,
            &mut |_, _, _| Ok(()),
        )
    }

    /// データ並列で `config.steps` ステップ学習する。
    ///
    /// 各ランクは自分の `dataset` で forward/backward し、勾配を
    /// [`all_reduce_gradients`](crate::all_reduce_gradients) で全ランク平均してから
    /// optimizer を進める。`link` は前後のランクと接続された [`RingLink`]。
    /// 全ランクで同じ LM 構成・同じパラメータ順・同じ `config` を渡すこと
    /// （`dataset` だけがデータシャードとして異なってよい）。検証とチェックポイントは
    /// 扱わない。
    #[allow(clippy::too_many_arguments)]
    pub fn run_distributed(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
        link: &mut impl RingLink,
        rank: usize,
        world: usize,
    ) -> Result<TrainReport> {
        self.run_distributed_inner(graph, be, lm, dataset, fixed_len, link, rank, world, None)
    }

    /// [`Self::run_distributed`] に加え、**rank 0 の**チェックポイントを全ランクへ配り、
    /// 各ランクが自分の `target` へ `checkpoint_every` ごと（と最終ステップ後）に保存する。
    ///
    /// 全ランクのパラメータは勾配平均により一致しているため、rank 0 が作ったものを
    /// ネットワークで配ればよい。共有ストレージは不要で、各ランクのストアは
    /// ローカルで構わない。保存後は全ランクの書き込み成否を AllReduce で確認する。
    #[allow(clippy::too_many_arguments)]
    pub fn run_distributed_with_checkpoint(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
        link: &mut impl RingLink,
        rank: usize,
        world: usize,
        target: (&dyn Store, &str),
    ) -> Result<TrainReport> {
        self.run_distributed_inner(
            graph,
            be,
            lm,
            dataset,
            fixed_len,
            link,
            rank,
            world,
            Some(target),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_distributed_inner(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
        link: &mut impl RingLink,
        rank: usize,
        world: usize,
        ckpt: Option<(&dyn Store, &str)>,
    ) -> Result<TrainReport> {
        if world == 0 {
            return Err(Error::invalid_argument("Trainer: world must be > 0"));
        }
        if rank >= world {
            return Err(Error::invalid_argument(format!(
                "Trainer: rank {rank} is outside world {world}"
            )));
        }
        let c = self.config.clone();
        let params = lm.params();
        let mut losses = Vec::with_capacity(c.steps);
        let mut learning_rates = Vec::with_capacity(c.steps);
        let mut epoch = 0u64;
        let mut batches = c_batches(&c, dataset, epoch)?;
        let mut idx = 0;
        for step in 1..=c.steps {
            if idx >= batches.len() {
                epoch += 1;
                batches = c_batches(&c, dataset, epoch)?;
                idx = 0;
            }
            let batch = &batches[idx];
            idx += 1;

            graph.truncate(fixed_len);
            let seq = batch[0].0.len();
            let mut tokens = Vec::with_capacity(batch.len() * seq);
            let mut targets = Vec::with_capacity(batch.len() * seq);
            for (input, target) in batch {
                tokens.extend_from_slice(input);
                targets.extend_from_slice(target);
            }
            let logits = if self.dropout > 0.0 {
                lm.forward_batch_train(
                    graph,
                    be,
                    &tokens,
                    batch.len(),
                    seq,
                    self.dropout,
                    c.seed ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                )?
            } else {
                lm.forward_batch(graph, be, &tokens, batch.len(), seq)?
            };
            let mean = graph.cross_entropy(be, logits, &targets)?;
            let value = graph.value(mean)?.to_vec()[0];
            if !value.is_finite() {
                return Err(Error::invalid_argument(format!(
                    "loss became non-finite at step {step}"
                )));
            }
            losses.push(value);
            graph.backward(be, mean)?;
            all_reduce_gradients(graph, &params, link, rank, world)?;
            if let Some(max_norm) = c.max_grad_norm {
                clip_grad_norm(graph, &params, max_norm)?;
            }
            let lr = c.schedule.learning_rate(c.learning_rate, step - 1, c.steps);
            self.optimizer.set_lr(lr)?;
            learning_rates.push(lr);
            self.optimizer.step(graph, &params)?;

            if let Some((store, key)) = ckpt {
                let due = c.checkpoint_every.is_some_and(|n| step % n == 0) || step == c.steps;
                if due {
                    let mut root_bytes = None;
                    let mut build_err = None;
                    if rank == 0 {
                        graph.truncate(fixed_len);
                        let built = (|| {
                            let mut checkpoint = Checkpoint::new();
                            for (name, id) in lm.named_params(graph) {
                                checkpoint.insert(name, graph.value(id)?.clone())?;
                            }
                            checkpoint.to_bytes()
                        })();
                        match built {
                            Ok(bytes) => root_bytes = Some(bytes),
                            Err(e) => build_err = Some(e),
                        }
                    }
                    // 共有ストレージが無くても、rank 0 のチェックポイントを全ランクへ配る。
                    let bytes = broadcast_checkpoint_bytes(link, rank, world, root_bytes)?;
                    if bytes.is_empty() {
                        return Err(build_err
                            .unwrap_or_else(|| Error::io("distributed checkpoint is empty")));
                    }
                    // 各ランクが自分のストアへ書く（rank 0 も含む）。
                    let mut written = vec![0.0f32; world];
                    let put = store.put(key, &bytes);
                    if put.is_ok() {
                        written[rank] = 1.0;
                    }
                    all_reduce_sum(link, rank, world, &mut written)?;
                    put?;
                    let written_total: f32 = written.iter().sum();
                    if written_total < world as f32 {
                        return Err(Error::io(
                            "distributed checkpoint was not written by all ranks",
                        ));
                    }
                }
            }
        }
        graph.truncate(fixed_len);
        Ok(TrainReport {
            steps: c.steps,
            initial_loss: losses[0],
            final_loss: losses[losses.len() - 1],
            losses,
            learning_rates,
            val_losses: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner(
        &mut self,
        graph: &mut Graph,
        be: &impl Backend,
        lm: &TransformerLm,
        dataset: &TokenDataset,
        fixed_len: usize,
        ckpt: Option<(&dyn Store, &str)>,
        val: Option<&TokenDataset>,
        validation: Option<&ValidationConfig>,
        on_eval: &mut dyn FnMut(usize, &Graph, f32) -> Result<()>,
    ) -> Result<TrainReport> {
        let c = self.config.clone();
        let params = lm.params();
        let mut losses = Vec::with_capacity(c.steps);
        let mut learning_rates = Vec::with_capacity(c.steps);
        let mut val_losses = Vec::new();
        let mut epoch = 0u64;
        let mut batches = c_batches(&c, dataset, epoch)?;
        let mut idx = 0;
        for step in 1..=c.steps {
            if idx >= batches.len() {
                epoch += 1;
                batches = c_batches(&c, dataset, epoch)?;
                idx = 0;
            }
            let batch = &batches[idx];
            idx += 1;

            graph.truncate(fixed_len);
            let seq = batch[0].0.len();
            let mut tokens = Vec::with_capacity(batch.len() * seq);
            let mut targets = Vec::with_capacity(batch.len() * seq);
            for (input, target) in batch {
                tokens.extend_from_slice(input);
                targets.extend_from_slice(target);
            }
            let logits = if self.dropout > 0.0 {
                lm.forward_batch_train(
                    graph,
                    be,
                    &tokens,
                    batch.len(),
                    seq,
                    self.dropout,
                    c.seed ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                )?
            } else {
                lm.forward_batch(graph, be, &tokens, batch.len(), seq)?
            };
            let mean = graph.cross_entropy(be, logits, &targets)?;
            let value = graph.value(mean)?.to_vec()[0];
            if !value.is_finite() {
                return Err(Error::invalid_argument(format!(
                    "loss became non-finite at step {step}"
                )));
            }
            losses.push(value);
            graph.backward(be, mean)?;
            if let Some(max_norm) = c.max_grad_norm {
                clip_grad_norm(graph, &params, max_norm)?;
            }
            let lr = c.schedule.learning_rate(c.learning_rate, step - 1, c.steps);
            self.optimizer.set_lr(lr)?;
            learning_rates.push(lr);
            self.optimizer.step(graph, &params)?;

            if let Some(v) = val {
                let due = validation.is_some_and(|cfg| step % cfg.every == 0);
                if due || step == c.steps {
                    let vl = self.evaluate(graph, be, lm, v, fixed_len)?;
                    val_losses.push((step, vl));
                    on_eval(step, graph, vl)?;
                }
            }

            if let Some((store, key)) = ckpt {
                let due = c.checkpoint_every.is_some_and(|n| step % n == 0);
                if due || step == c.steps {
                    graph.truncate(fixed_len);
                    self.save(graph, lm, store, key)?;
                }
            }
        }
        graph.truncate(fixed_len);
        Ok(TrainReport {
            steps: c.steps,
            initial_loss: losses[0],
            final_loss: losses[losses.len() - 1],
            losses,
            learning_rates,
            val_losses,
        })
    }

    /// LM の全パラメータを `Checkpoint` にして `store` の `key` へ保存する。
    pub fn save(
        &self,
        graph: &Graph,
        lm: &TransformerLm,
        store: &(impl Store + ?Sized),
        key: &str,
    ) -> Result<()> {
        let mut ckpt = Checkpoint::new();
        for (name, id) in lm.named_params(graph) {
            ckpt.insert(name, graph.value(id)?.clone())?;
        }
        ckpt.save(store, key)
    }

    /// [`Self::save`] の非同期版。パラメータを複製したあと、書き込みを別スレッドで行う。
    ///
    /// 返したハンドルを join すると保存結果が得られる。学習ステップを進めながら
    /// チェックポイントのディスク書き込みを重ねられる。
    pub fn save_async<S>(
        &self,
        graph: &Graph,
        lm: &TransformerLm,
        store: S,
        key: String,
    ) -> Result<std::thread::JoinHandle<Result<()>>>
    where
        S: Store + Send + 'static,
    {
        let mut ckpt = Checkpoint::new();
        for (name, id) in lm.named_params(graph) {
            ckpt.insert(name, graph.value(id)?.clone())?;
        }
        std::thread::Builder::new()
            .name("nexyra-checkpoint".into())
            .spawn(move || ckpt.save(&store, &key))
            .map_err(|e| Error::io(format!("checkpoint thread: {e}")))
    }

    /// `store` の `key` から読み、`lm` の既存パラメータ葉を `set_value` で更新する。
    ///
    /// key が無いとき `must_exist` が真ならエラー、偽なら `Ok(false)`（何も変更しない）。
    /// 読めたら `Ok(true)`。名前が欠けている・形状が違う場合は、何も更新せずエラー。
    pub fn load(
        graph: &mut Graph,
        lm: &TransformerLm,
        store: &(impl Store + ?Sized),
        key: &str,
        must_exist: bool,
    ) -> Result<bool> {
        let Some(ckpt) = Checkpoint::load(store, key, must_exist)? else {
            return Ok(false);
        };
        let named = lm.named_params(graph);
        let mut updates = Vec::with_capacity(named.len());
        let mut missing = Vec::new();
        for (name, id) in named {
            let Some(t) = ckpt.get(&name) else {
                // チェックポイントに無いパラメータ（例: 旧形式に無い位置テーブル）は
                // 初期値のままにする。ゼロ初期化のパラメータなら warm-start しても
                // 初期挙動は変わらない。
                missing.push(name);
                continue;
            };
            if t.shape() != graph.value(id)?.shape() {
                return Err(Error::shape(format!(
                    "checkpoint parameter {name:?} has a different shape"
                )));
            }
            updates.push((id, t.clone()));
        }
        for (id, t) in updates {
            graph.set_value(id, t)?;
        }
        if !missing.is_empty() {
            eprintln!(
                "checkpoint {}: parameters kept at their initial values: {}",
                key,
                missing.join(", ")
            );
        }
        Ok(true)
    }
}

fn c_batches(
    c: &TrainConfig,
    dataset: &TokenDataset,
    epoch: u64,
) -> Result<Vec<crate::dataset::Batch>> {
    let b = dataset.batches(c.seq_len, c.batch_size, c.seed, epoch)?;
    if b.is_empty() {
        return Err(Error::invalid_argument(
            "dataset has fewer windows than batch_size",
        ));
    }
    Ok(b)
}
