//! SPIR-V モジュールを単語（`u32`）列として組み立てる最小限のビルダー。
//!
//! 外部のシェーダコンパイラを使わずに、要素演算カーネルに必要な命令だけを
//! 型安全に近い形で出力する。サポート外の命令は意図的に用意していない。
//!
//! - ID は [`SpirvBuilder`] のメソッドからのみ発行されるため重複せず、
//!   `bound`（ID の上限 + 1）は常に整合する。
//! - 型と定数は内容で重複排除される。
//! - 誤用（閉じていない関数、置かれていないラベル、未宣言のエントリポイント等）は
//!   パニックで検出する。

use std::collections::{HashMap, HashSet};

/// SPIR-V のマジックナンバー。
pub const MAGIC: u32 = 0x0723_0203;
/// SPIR-V バージョン 1.3（`StorageBuffer` ストレージクラスがコアに含まれる）。
pub const VERSION_1_3: u32 = 0x0001_0300;
/// SPIR-V バージョン 1.0。
pub const VERSION_1_0: u32 = 0x0001_0000;

/// GLSL.std.450 の `Sqrt`。
pub const GLSL_SQRT: u32 = 31;
/// GLSL.std.450 の `Exp`。
pub const GLSL_EXP: u32 = 27;

mod op {
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const EXT_INST: u32 = 12;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_PARAMETER: u32 = 55;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const PTR_ACCESS_CHAIN: u32 = 67;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const CONVERT_U_TO_F: u32 = 112;
    pub const UCONVERT: u32 = 113;
    pub const BITCAST: u32 = 124;
    pub const IADD: u32 = 128;
    pub const FADD: u32 = 129;
    pub const ISUB: u32 = 130;
    pub const FSUB: u32 = 131;
    pub const IMUL: u32 = 132;
    pub const UDIV: u32 = 134;
    pub const FMUL: u32 = 133;
    pub const FDIV: u32 = 136;
    pub const UMOD: u32 = 137;
    pub const LOGICAL_AND: u32 = 167;
    pub const SELECT: u32 = 169;
    pub const ULESS_THAN: u32 = 176;
    pub const FORD_GREATER_THAN: u32 = 186;
    pub const SHIFT_RIGHT_LOGICAL: u32 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    pub const SHIFT_LEFT_LOGICAL: u32 = 196;
    pub const BITWISE_AND: u32 = 199;
    pub const CONTROL_BARRIER: u32 = 224;
    pub const PHI: u32 = 245;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
}

/// SPIR-V の ID（結果 ID）。[`SpirvBuilder`] からのみ発行される。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Id(u32);

impl Id {
    /// 生の ID 値。
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// ストレージクラス。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageClass {
    /// シェーダ入力。
    Input = 1,
    /// シェーダ出力。
    Output = 3,
    /// プライベート（呼び出しごと）変数。
    Private = 6,
    /// 関数ローカル（ポインタ型のみ。モジュールスコープの変数には使えない）。
    Function = 7,
    /// ワークグループ内共有メモリ。
    Workgroup = 4,
    /// カーネル引数の物理ポインタ（Level Zero / OpenCL）。
    CrossWorkgroup = 5,
    /// Push constant。
    PushConstant = 9,
    /// Storage buffer（SPIR-V 1.3 以降）。
    StorageBuffer = 12,
}

/// 組み込み変数。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BuiltIn {
    /// `WorkgroupId`。
    WorkgroupId = 26,
    /// `LocalInvocationId`。
    LocalInvocationId = 27,
    /// `WorkgroupSize`。
    WorkgroupSize = 25,
    /// `GlobalInvocationId`。
    GlobalInvocationId = 28,
}

/// 命令列を `(語数 << 16) | opcode` 形式で書き出す。
fn push_inst(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    let count = operands.len() + 1;
    assert!(count <= 0xFFFF, "instruction too long");
    out.push(((count as u32) << 16) | opcode);
    out.extend_from_slice(operands);
}

/// 文字列リテラルを SPIR-V の単語列（NUL 終端、リトルエンディアンで詰める）にする。
pub fn encode_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    assert!(!bytes.contains(&0), "string must not contain NUL");
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// SPIR-V モジュールビルダー。
///
/// 論理レイアウトの順序（capability → memory model → entry point →
/// execution mode → annotation → 型/定数/大域変数 → 関数）は [`finish`](Self::finish)
/// が保証する。呼び出し側は各メソッドを任意の順で呼べるが、
/// **型・定数・変数は使う前に作成すること**（ID が先に存在する必要があるため
/// 自然とそうなる）。
#[derive(Debug)]
pub struct SpirvBuilder {
    version: u32,
    next_id: u32,
    capabilities: Vec<u32>,
    ext_inst_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    functions: Vec<u32>,
    dedup: HashMap<Vec<u32>, Id>,
    decorations: HashSet<Vec<u32>>,
    entry_count: usize,
    execution_model: u32,
    function_open: bool,
    block_open: bool,
    placed_labels: HashSet<Id>,
    referenced_labels: HashSet<Id>,
    /// `reserve_value_id` で確保済みでまだ定義されていない ID。
    reserved_values: HashSet<Id>,
    /// 現在のブロックに `OpPhi` 以外の命令が既にあるか。
    block_has_non_phi: bool,
}

/// SPIR-V のモジュール種別（preamble の組み合わせ）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    /// Vulkan などのシェーダ環境（`Shader` / Logical / GLSL450）。
    Shader,
    /// Level Zero のカーネル環境（`Kernel` + `Addresses` / Physical64 / OpenCL）。
    Kernel,
}

impl Target {
    /// エントリポイントの実行モデル（`ExecutionModel`）。
    const fn execution_model(self) -> u32 {
        match self {
            Self::Shader => 5, // GLCompute
            Self::Kernel => 6, // Kernel
        }
    }
}

impl SpirvBuilder {
    /// 指定バージョンで Vulkan 向けのビルダーを作る。`Shader` capability と
    /// Logical / GLSL450 メモリモデルを自動的に宣言する。
    ///
    /// `StorageBuffer` を使うには [`VERSION_1_3`] 以上が必要。
    pub fn new(version: u32) -> Self {
        Self::with_target(version, Target::Shader)
    }

    /// 指定バージョンで Level Zero 向けのビルダーを作る。`Addresses` と `Kernel`
    /// capability、Physical64 / OpenCL メモリモデルを自動的に宣言する。
    ///
    /// Level Zero ではエントリポイントの実行モデルが `Kernel` で、カーネル引数は
    /// [`begin_function_with_params`](Self::begin_function_with_params) で宣言する
    /// `OpFunctionParameter` になる。バッファは
    /// [`StorageClass::CrossWorkgroup`] のポインタで受け取る。
    pub fn for_kernel(version: u32) -> Self {
        Self::with_target(version, Target::Kernel)
    }

    fn with_target(version: u32, target: Target) -> Self {
        let mut capabilities = Vec::new();
        match target {
            Target::Shader => push_inst(&mut capabilities, op::CAPABILITY, &[1]), // Shader
            Target::Kernel => {
                // Addresses, Kernel, Int64（Physical64 の size_t に必要）。
                push_inst(&mut capabilities, op::CAPABILITY, &[4]);
                push_inst(&mut capabilities, op::CAPABILITY, &[6]);
                push_inst(&mut capabilities, op::CAPABILITY, &[11]);
            }
        }
        let mut memory_model = Vec::new();
        match target {
            // Logical, GLSL450
            Target::Shader => push_inst(&mut memory_model, op::MEMORY_MODEL, &[0, 1]),
            // Physical64, OpenCL
            Target::Kernel => push_inst(&mut memory_model, op::MEMORY_MODEL, &[2, 2]),
        }
        Self {
            version,
            next_id: 1,
            capabilities,
            ext_inst_imports: Vec::new(),
            memory_model,
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            annotations: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            dedup: HashMap::new(),
            decorations: HashSet::new(),
            entry_count: 0,
            execution_model: target.execution_model(),
            function_open: false,
            block_open: false,
            placed_labels: HashSet::new(),
            referenced_labels: HashSet::new(),
            reserved_values: HashSet::new(),
            block_has_non_phi: false,
        }
    }

    /// 新しい一意な ID を発行する（前方参照するラベル用にも使う）。
    pub fn fresh_id(&mut self) -> Id {
        let id = Id(self.next_id);
        self.next_id = self.next_id.checked_add(1).expect("id overflow");
        id
    }

    /// 現在の bound（発行済み最大 ID + 1）。
    pub fn bound(&self) -> u32 {
        self.next_id
    }

    // ---- 型 ----

    /// 結果型を持たない型宣言命令（`OpType*`）を重複排除して出力する。
    fn dedup_global(&mut self, opcode: u32, operands: &[u32]) -> Id {
        self.dedup_inner(opcode, None, operands)
    }

    /// 結果型を持つ命令（`OpConstant`）を重複排除して出力する。
    fn dedup_typed(&mut self, opcode: u32, ty: Id, operands: &[u32]) -> Id {
        self.dedup_inner(opcode, Some(ty), operands)
    }

    fn dedup_inner(&mut self, opcode: u32, ty: Option<Id>, operands: &[u32]) -> Id {
        let mut key = Vec::with_capacity(operands.len() + 1);
        key.push(opcode);
        key.extend(ty.map(|t| t.0));
        key.extend_from_slice(operands);
        if let Some(&id) = self.dedup.get(&key) {
            return id;
        }
        let id = self.fresh_id();
        let mut words = Vec::with_capacity(operands.len() + 2);
        words.extend(ty.map(|t| t.0));
        words.push(id.0);
        words.extend_from_slice(operands);
        push_inst(&mut self.globals, opcode, &words);
        self.dedup.insert(key, id);
        id
    }

    /// `void` 型。
    pub fn type_void(&mut self) -> Id {
        self.dedup_global(op::TYPE_VOID, &[])
    }

    /// `bool` 型。
    pub fn type_bool(&mut self) -> Id {
        self.dedup_global(op::TYPE_BOOL, &[])
    }

    /// 符号なし 32 ビット整数型。
    pub fn type_u32(&mut self) -> Id {
        self.dedup_global(op::TYPE_INT, &[32, 0])
    }

    /// 符号付き 32 ビット整数型。
    pub fn type_i32(&mut self) -> Id {
        self.dedup_global(op::TYPE_INT, &[32, 1])
    }

    /// 符号なし 64 ビット整数型。
    pub fn type_u64(&mut self) -> Id {
        self.dedup_global(op::TYPE_INT, &[64, 0])
    }

    /// 32 ビット浮動小数点型。
    pub fn type_f32(&mut self) -> Id {
        self.dedup_global(op::TYPE_FLOAT, &[32])
    }

    /// ベクタ型。
    pub fn type_vector(&mut self, component: Id, count: u32) -> Id {
        assert!((2..=4).contains(&count), "vector size must be 2..=4");
        self.dedup_global(op::TYPE_VECTOR, &[component.0, count])
    }

    /// `vec4`（f32 × 4）型。
    pub fn type_vec4(&mut self) -> Id {
        let f = self.type_f32();
        self.type_vector(f, 4)
    }

    /// 固定長配列型。`length` は `u32` 定数の ID。
    pub fn type_array(&mut self, element: Id, length: Id) -> Id {
        self.dedup_global(op::TYPE_ARRAY, &[element.0, length.0])
    }

    /// 実行時配列型。
    pub fn type_runtime_array(&mut self, element: Id) -> Id {
        self.dedup_global(op::TYPE_RUNTIME_ARRAY, &[element.0])
    }

    /// 構造体型。
    pub fn type_struct(&mut self, members: &[Id]) -> Id {
        let ops: Vec<u32> = members.iter().map(|m| m.0).collect();
        self.dedup_global(op::TYPE_STRUCT, &ops)
    }

    /// ポインタ型。
    pub fn type_pointer(&mut self, class: StorageClass, pointee: Id) -> Id {
        self.dedup_global(op::TYPE_POINTER, &[class as u32, pointee.0])
    }

    /// 関数型。
    pub fn type_function(&mut self, ret: Id, params: &[Id]) -> Id {
        let mut ops = vec![ret.0];
        ops.extend(params.iter().map(|p| p.0));
        self.dedup_global(op::TYPE_FUNCTION, &ops)
    }

    // ---- 定数・変数 ----

    /// `u32` 定数。
    pub fn const_u32(&mut self, value: u32) -> Id {
        let ty = self.type_u32();
        self.dedup_typed(op::CONSTANT, ty, &[value])
    }

    /// `i32` 定数（ビットパターンで重複排除する）。
    pub fn const_i32(&mut self, value: i32) -> Id {
        let ty = self.type_i32();
        self.dedup_typed(op::CONSTANT, ty, &[value as u32])
    }

    /// `f32` 定数（ビットパターンで重複排除する）。
    pub fn const_f32(&mut self, value: f32) -> Id {
        let ty = self.type_f32();
        self.dedup_typed(op::CONSTANT, ty, &[value.to_bits()])
    }

    /// `OpExtInstImport`。`GLSL.std.450` などの拡張命令セットを読み込む。
    ///
    /// 戻り値は `OpExtInst` の set オペランドに渡す。
    pub fn ext_inst_import(&mut self, name: &str) -> Id {
        let id = self.fresh_id();
        let mut ops = vec![id.0];
        ops.extend(encode_string(name));
        push_inst(&mut self.ext_inst_imports, op::EXT_INST_IMPORT, &ops);
        id
    }

    /// `OpExtInst`。`set` は [`ext_inst_import`](Self::ext_inst_import) の戻り値、
    /// `instruction` は拡張命令の番号（例: [`GLSL_SQRT`]）。
    pub fn ext_inst(&mut self, ty: Id, set: Id, instruction: u32, args: &[Id]) -> Id {
        let mut ops = vec![set.0, instruction];
        ops.extend(args.iter().map(|a| a.0));
        self.body_result(op::EXT_INST, ty, &ops)
    }

    /// モジュールスコープの変数。`pointer_type` は `class` のポインタ型であること。
    ///
    /// 変数は重複排除されず、呼ぶたびに新しい ID を返す。
    ///
    /// # Panics
    /// `class` が [`StorageClass::Function`] の場合。
    pub fn variable(&mut self, pointer_type: Id, class: StorageClass) -> Id {
        assert!(
            class != StorageClass::Function,
            "module-scope variable cannot use Function storage class"
        );
        let id = self.fresh_id();
        push_inst(
            &mut self.globals,
            op::VARIABLE,
            &[pointer_type.0, id.0, class as u32],
        );
        id
    }

    // ---- 装飾 ----

    fn decorate_raw(&mut self, opcode: u32, operands: Vec<u32>) {
        let mut key = vec![opcode];
        key.extend_from_slice(&operands);
        if self.decorations.insert(key) {
            push_inst(&mut self.annotations, opcode, &operands);
        }
    }

    /// `DescriptorSet` 装飾。
    pub fn decorate_descriptor_set(&mut self, target: Id, set: u32) {
        self.decorate_raw(op::DECORATE, vec![target.0, 34, set]);
    }

    /// `Binding` 装飾。
    pub fn decorate_binding(&mut self, target: Id, binding: u32) {
        self.decorate_raw(op::DECORATE, vec![target.0, 33, binding]);
    }

    /// `BuiltIn` 装飾。
    pub fn decorate_builtin(&mut self, target: Id, builtin: BuiltIn) {
        self.decorate_raw(op::DECORATE, vec![target.0, 11, builtin as u32]);
    }

    /// `Location` 装飾。
    pub fn decorate_location(&mut self, target: Id, location: u32) {
        self.decorate_raw(op::DECORATE, vec![target.0, 30, location]);
    }

    /// `Block` 装飾（構造体型用）。
    pub fn decorate_block(&mut self, struct_type: Id) {
        self.decorate_raw(op::DECORATE, vec![struct_type.0, 2]);
    }

    /// `ArrayStride` 装飾（実行時配列型用、バイト単位）。
    pub fn decorate_array_stride(&mut self, array_type: Id, stride: u32) {
        self.decorate_raw(op::DECORATE, vec![array_type.0, 6, stride]);
    }

    /// 構造体メンバの `Offset` 装飾（バイト単位）。
    pub fn decorate_member_offset(&mut self, struct_type: Id, member: u32, offset: u32) {
        self.decorate_raw(op::MEMBER_DECORATE, vec![struct_type.0, member, 35, offset]);
    }

    // ---- エントリポイント ----

    /// エントリポイントを宣言する。実行モデルはビルダーの種別に従う
    /// （Vulkan は `GLCompute`、Level Zero は `Kernel`）。
    ///
    /// `interface` には、その関数が使う Input/Output 変数を列挙する
    /// （SPIR-V 1.3 まで StorageBuffer / PushConstant は含めない）。
    pub fn entry_point(&mut self, function: Id, name: &str, interface: &[Id]) {
        let mut ops = vec![self.execution_model, function.0];
        ops.extend(encode_string(name));
        ops.extend(interface.iter().map(|i| i.0));
        push_inst(&mut self.entry_points, op::ENTRY_POINT, &ops);
        self.entry_count += 1;
    }

    /// `LocalSize` 実行モードを宣言する。
    pub fn execution_mode_local_size(&mut self, function: Id, x: u32, y: u32, z: u32) {
        assert!(x > 0 && y > 0 && z > 0, "local size must be non-zero");
        push_inst(
            &mut self.execution_modes,
            op::EXECUTION_MODE,
            &[function.0, 17, x, y, z],
        );
    }

    // ---- 関数 ----

    /// 関数の定義を開始する。戻り値は関数 ID。
    ///
    /// # Panics
    /// すでに別の関数が開いている場合。
    pub fn begin_function(&mut self, return_type: Id, function_type: Id) -> Id {
        assert!(!self.function_open, "function already open");
        let id = self.fresh_id();
        push_inst(
            &mut self.functions,
            op::FUNCTION,
            &[return_type.0, id.0, 0, function_type.0],
        );
        self.function_open = true;
        self.block_open = false;
        id
    }

    /// パラメータ付きで関数の定義を開始する。戻り値は `(関数 ID, パラメータ ID 列)`。
    ///
    /// Level Zero のカーネル引数はこの `OpFunctionParameter` で宣言する。
    /// `function_type` は `param_types` を含む [`type_function`](Self::type_function)
    /// であること。
    ///
    /// # Panics
    /// すでに別の関数が開いている場合。
    pub fn begin_function_with_params(
        &mut self,
        return_type: Id,
        function_type: Id,
        param_types: &[Id],
    ) -> (Id, Vec<Id>) {
        assert!(!self.function_open, "function already open");
        let id = self.fresh_id();
        push_inst(
            &mut self.functions,
            op::FUNCTION,
            &[return_type.0, id.0, 0, function_type.0],
        );
        let params = param_types
            .iter()
            .map(|ty| {
                let param = self.fresh_id();
                push_inst(
                    &mut self.functions,
                    op::FUNCTION_PARAMETER,
                    &[ty.0, param.0],
                );
                param
            })
            .collect();
        self.function_open = true;
        self.block_open = false;
        (id, params)
    }

    /// 関数を閉じる。最後の基本ブロックは終端命令済みであること。
    ///
    /// # Panics
    /// 関数が開いていない、または最後のブロックが終端されていない場合。
    pub fn end_function(&mut self) {
        assert!(self.function_open, "no open function");
        assert!(!self.block_open, "last block is not terminated");
        push_inst(&mut self.functions, op::FUNCTION_END, &[]);
        self.function_open = false;
    }

    /// 前方参照用のラベル ID を発行する（[`place_label`](Self::place_label) で配置する）。
    pub fn new_label(&mut self) -> Id {
        self.fresh_id()
    }

    /// ラベルを配置して基本ブロックを開始する。
    ///
    /// # Panics
    /// 関数外、直前のブロックが未終端、またはラベルが配置済みの場合。
    pub fn place_label(&mut self, label: Id) {
        assert!(self.function_open, "label outside function");
        assert!(!self.block_open, "previous block is not terminated");
        assert!(self.placed_labels.insert(label), "label placed twice");
        push_inst(&mut self.functions, op::LABEL, &[label.0]);
        self.block_open = true;
        self.block_has_non_phi = false;
    }

    fn body(&mut self, opcode: u32, operands: &[u32]) {
        assert!(self.block_open, "instruction outside a basic block");
        if opcode != op::PHI {
            self.block_has_non_phi = true;
        }
        push_inst(&mut self.functions, opcode, operands);
    }

    /// 後で `*_into` で定義する値 ID を前方参照用に確保する（`OpPhi` のループ搬送値用）。
    ///
    /// `finish` までに必ず定義すること。
    pub fn reserve_value_id(&mut self) -> Id {
        let id = self.fresh_id();
        self.reserved_values.insert(id);
        id
    }

    fn body_result_into(&mut self, id: Id, opcode: u32, ty: Id, operands: &[u32]) {
        assert!(
            self.reserved_values.remove(&id),
            "id was not reserved or is already defined"
        );
        let mut ops = vec![ty.0, id.0];
        ops.extend_from_slice(operands);
        self.body(opcode, &ops);
    }

    fn body_result(&mut self, opcode: u32, ty: Id, operands: &[u32]) -> Id {
        let id = self.fresh_id();
        let mut ops = vec![ty.0, id.0];
        ops.extend_from_slice(operands);
        self.body(opcode, &ops);
        id
    }

    fn terminate(&mut self, opcode: u32, operands: &[u32]) {
        self.body(opcode, operands);
        self.block_open = false;
    }

    /// `OpAccessChain`。`result_ptr_type` は結果のポインタ型。
    pub fn access_chain(&mut self, result_ptr_type: Id, base: Id, indices: &[Id]) -> Id {
        let mut ops = vec![base.0];
        ops.extend(indices.iter().map(|i| i.0));
        self.body_result(op::ACCESS_CHAIN, result_ptr_type, &ops)
    }

    /// `OpPtrAccessChain`（物理ポインタの要素演算）。`element` 個だけ `base` を
    /// 進めたポインタを返す。Level Zero / OpenCL の `__global float*` の
    /// `p[index]` に対応する。
    pub fn ptr_access_chain(&mut self, result_ptr_type: Id, base: Id, element: Id) -> Id {
        self.body_result(op::PTR_ACCESS_CHAIN, result_ptr_type, &[base.0, element.0])
    }

    /// `OpLoad`。
    pub fn load(&mut self, ty: Id, pointer: Id) -> Id {
        self.body_result(op::LOAD, ty, &[pointer.0])
    }

    /// `OpStore`。
    pub fn store(&mut self, pointer: Id, value: Id) {
        self.body(op::STORE, &[pointer.0, value.0]);
    }

    /// `OpFAdd`。
    pub fn fadd(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::FADD, ty, &[a.0, b.0])
    }

    /// `OpIAdd`（整数）。
    pub fn iadd(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::IADD, ty, &[a.0, b.0])
    }

    /// `OpIAdd`。結果 ID は [`reserve_value_id`](Self::reserve_value_id) で確保したもの。
    pub fn iadd_into(&mut self, result: Id, ty: Id, a: Id, b: Id) {
        self.body_result_into(result, op::IADD, ty, &[a.0, b.0]);
    }

    /// `OpIMul`（整数）。
    pub fn imul(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::IMUL, ty, &[a.0, b.0])
    }

    /// `OpUDiv`（符号なし整数の除算）。
    pub fn udiv(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::UDIV, ty, &[a.0, b.0])
    }

    /// `OpUMod`（符号なし整数の剰余）。
    pub fn umod(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::UMOD, ty, &[a.0, b.0])
    }

    /// `OpBitcast`。幅が同じ型同士のビット再解釈。
    pub fn bitcast(&mut self, ty: Id, value: Id) -> Id {
        self.body_result(op::BITCAST, ty, &[value.0])
    }

    /// `OpBitwiseAnd`。
    pub fn bitwise_and(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::BITWISE_AND, ty, &[a.0, b.0])
    }

    /// `OpShiftRightLogical`。`shift` は u32。
    pub fn shift_right_logical(&mut self, ty: Id, value: Id, shift: Id) -> Id {
        self.body_result(op::SHIFT_RIGHT_LOGICAL, ty, &[value.0, shift.0])
    }

    /// `OpShiftRightArithmetic`。`shift` は u32。
    pub fn shift_right_arithmetic(&mut self, ty: Id, value: Id, shift: Id) -> Id {
        self.body_result(op::SHIFT_RIGHT_ARITHMETIC, ty, &[value.0, shift.0])
    }

    /// `OpShiftLeftLogical`。`shift` は u32。
    pub fn shift_left_logical(&mut self, ty: Id, value: Id, shift: Id) -> Id {
        self.body_result(op::SHIFT_LEFT_LOGICAL, ty, &[value.0, shift.0])
    }

    /// `OpFAdd`。結果 ID は [`reserve_value_id`](Self::reserve_value_id) で確保したもの。
    pub fn fadd_into(&mut self, result: Id, ty: Id, a: Id, b: Id) {
        self.body_result_into(result, op::FADD, ty, &[a.0, b.0]);
    }

    /// `OpLogicalAnd`（bool 同士）。
    pub fn logical_and(&mut self, bool_ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::LOGICAL_AND, bool_ty, &[a.0, b.0])
    }

    /// `OpPhi`。`incoming` は `(値, 直前ブロックのラベル)` の組。
    /// 値はループ搬送のため [`reserve_value_id`](Self::reserve_value_id) の前方参照でもよい。
    ///
    /// # Panics
    /// ブロックの先頭（他の命令より前）でない場合、または `incoming` が空の場合。
    pub fn phi(&mut self, ty: Id, incoming: &[(Id, Id)]) -> Id {
        assert!(!incoming.is_empty(), "phi needs at least one incoming edge");
        assert!(
            !self.block_has_non_phi,
            "OpPhi must precede other instructions in a block"
        );
        let mut ops = Vec::with_capacity(incoming.len() * 2);
        for &(value, parent) in incoming {
            ops.push(value.0);
            ops.push(parent.0);
            self.referenced_labels.insert(parent);
        }
        self.body_result(op::PHI, ty, &ops)
    }

    /// `OpLoopMerge`（フラグ None）。直後に分岐命令を置くこと。
    pub fn loop_merge(&mut self, merge: Id, continue_target: Id) {
        self.referenced_labels.insert(merge);
        self.referenced_labels.insert(continue_target);
        self.body(op::LOOP_MERGE, &[merge.0, continue_target.0, 0]);
    }

    /// `OpFMul`。
    pub fn fmul(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::FMUL, ty, &[a.0, b.0])
    }

    /// `OpFDiv`。
    pub fn fdiv(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::FDIV, ty, &[a.0, b.0])
    }

    /// `OpFSub`。
    pub fn fsub(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::FSUB, ty, &[a.0, b.0])
    }

    /// `OpConvertUToF`（符号なし整数から浮動小数）。
    pub fn convert_u_to_f(&mut self, ty: Id, value: Id) -> Id {
        self.body_result(op::CONVERT_U_TO_F, ty, &[value.0])
    }

    /// `OpULessThan`（結果は bool）。
    pub fn ult(&mut self, bool_ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::ULESS_THAN, bool_ty, &[a.0, b.0])
    }

    /// `OpUConvert`（符号なし整数の幅変換）。
    pub fn uconvert(&mut self, ty: Id, value: Id) -> Id {
        self.body_result(op::UCONVERT, ty, &[value.0])
    }

    /// `OpFOrdGreaterThan`（結果は bool。NaN では false）。
    pub fn ford_greater_than(&mut self, bool_ty: Id, a: Id, b: Id) -> Id {
        self.body_result(op::FORD_GREATER_THAN, bool_ty, &[a.0, b.0])
    }

    /// `OpSelect`（スカラ）。
    pub fn select(&mut self, ty: Id, cond: Id, if_true: Id, if_false: Id) -> Id {
        self.body_result(op::SELECT, ty, &[cond.0, if_true.0, if_false.0])
    }

    /// `OpSelect`。結果 ID は [`reserve_value_id`](Self::reserve_value_id) で確保したもの。
    pub fn select_into(&mut self, result: Id, ty: Id, cond: Id, if_true: Id, if_false: Id) {
        self.body_result_into(result, op::SELECT, ty, &[cond.0, if_true.0, if_false.0]);
    }

    /// `OpSelectionMerge`（フラグ None）。直後に `branch_conditional` を置くこと。
    pub fn selection_merge(&mut self, merge: Id) {
        self.referenced_labels.insert(merge);
        self.body(op::SELECTION_MERGE, &[merge.0, 0]);
    }

    /// `OpBranch`（ブロック終端）。
    pub fn branch(&mut self, target: Id) {
        self.referenced_labels.insert(target);
        self.terminate(op::BRANCH, &[target.0]);
    }

    /// `OpBranchConditional`（ブロック終端）。
    pub fn branch_conditional(&mut self, cond: Id, if_true: Id, if_false: Id) {
        self.referenced_labels.insert(if_true);
        self.referenced_labels.insert(if_false);
        self.terminate(op::BRANCH_CONDITIONAL, &[cond.0, if_true.0, if_false.0]);
    }

    /// `OpReturn`（ブロック終端）。
    pub fn ret(&mut self) {
        self.terminate(op::RETURN, &[]);
    }

    /// `OpControlBarrier`。`execution` / `memory` / `semantics` は `u32` 定数の ID。
    ///
    /// ワークグループ内の全呼び出しが一様な制御フローで到達すること。
    pub fn control_barrier(&mut self, execution: Id, memory: Id, semantics: Id) {
        self.body(op::CONTROL_BARRIER, &[execution.0, memory.0, semantics.0]);
    }

    // ---- 出力 ----

    /// モジュールを組み立てて単語列を返す。
    ///
    /// # Panics
    /// 関数が開いたまま、エントリポイントが無い、参照ラベルが未配置の場合。
    pub fn finish(self) -> Vec<u32> {
        assert!(!self.function_open, "function still open");
        assert!(self.entry_count > 0, "module has no entry point");
        assert!(
            self.reserved_values.is_empty(),
            "reserved value id was never defined"
        );
        assert!(
            self.referenced_labels.is_subset(&self.placed_labels),
            "branch to a label that was never placed"
        );
        let mut out = vec![MAGIC, self.version, 0, self.next_id, 0];
        for section in [
            &self.capabilities,
            &self.ext_inst_imports,
            &self.memory_model,
            &self.entry_points,
            &self.execution_modes,
            &self.annotations,
            &self.globals,
            &self.functions,
        ] {
            out.extend_from_slice(section);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_encoding_pads_to_word() {
        assert_eq!(encode_string("main"), vec![0x6e69_616d, 0]);
        assert_eq!(encode_string("abc"), vec![0x0063_6261]);
    }

    #[test]
    fn types_and_constants_are_deduplicated() {
        let mut b = SpirvBuilder::new(VERSION_1_3);
        assert_eq!(b.type_f32(), b.type_f32());
        assert_eq!(b.const_u32(7), b.const_u32(7));
        assert_ne!(b.const_u32(7), b.const_u32(8));
        let f = b.type_f32();
        assert_eq!(b.type_vector(f, 4), b.type_vec4());
        assert_eq!(b.const_f32(1.0), b.const_f32(1.0));
    }

    #[test]
    fn decorations_are_idempotent() {
        let mut b = SpirvBuilder::new(VERSION_1_3);
        let t = b.type_u32();
        b.decorate_binding(t, 0);
        let len = b.annotations.len();
        b.decorate_binding(t, 0);
        assert_eq!(b.annotations.len(), len);
    }

    #[test]
    #[should_panic(expected = "precede")]
    fn phi_after_other_instruction_is_rejected() {
        let mut b = SpirvBuilder::new(VERSION_1_3);
        let v = b.type_void();
        let u = b.type_u32();
        let c = b.const_u32(1);
        let ft = b.type_function(v, &[]);
        b.begin_function(v, ft);
        let l = b.new_label();
        b.place_label(l);
        b.iadd(u, c, c);
        b.phi(u, &[(c, l)]);
    }

    #[test]
    #[should_panic(expected = "never defined")]
    fn undefined_reserved_id_is_rejected() {
        let mut b = SpirvBuilder::new(VERSION_1_3);
        let v = b.type_void();
        let ft = b.type_function(v, &[]);
        let f = b.begin_function(v, ft);
        let l = b.new_label();
        b.place_label(l);
        b.reserve_value_id();
        b.ret();
        b.end_function();
        b.entry_point(f, "main", &[]);
        b.finish();
    }

    #[test]
    #[should_panic(expected = "not reserved")]
    fn into_requires_reservation() {
        let mut b = SpirvBuilder::new(VERSION_1_3);
        let v = b.type_void();
        let u = b.type_u32();
        let c = b.const_u32(1);
        let ft = b.type_function(v, &[]);
        b.begin_function(v, ft);
        let l = b.new_label();
        b.place_label(l);
        let x = b.fresh_id();
        b.iadd_into(x, u, c, c);
    }

    #[test]
    #[should_panic(expected = "no entry point")]
    fn finish_requires_entry_point() {
        SpirvBuilder::new(VERSION_1_3).finish();
    }

    #[test]
    #[should_panic(expected = "never placed")]
    fn unplaced_label_is_rejected() {
        let mut b = SpirvBuilder::new(VERSION_1_3);
        let v = b.type_void();
        let ft = b.type_function(v, &[]);
        let f = b.begin_function(v, ft);
        let l = b.new_label();
        let missing = b.new_label();
        b.place_label(l);
        b.branch(missing);
        b.end_function();
        b.entry_point(f, "main", &[]);
        b.finish();
    }

    #[test]
    #[should_panic(expected = "not terminated")]
    fn unterminated_block_is_rejected() {
        let mut b = SpirvBuilder::new(VERSION_1_3);
        let v = b.type_void();
        let ft = b.type_function(v, &[]);
        b.begin_function(v, ft);
        let l = b.new_label();
        b.place_label(l);
        b.end_function();
    }
}
