//! 要素演算カーネルの SPIR-V 生成。契約の詳細はクレート直下のドキュメントを参照。

use crate::spirv::{BuiltIn, Id, SpirvBuilder, StorageClass, VERSION_1_0, VERSION_1_3};

/// カーネルのワークグループサイズ（X 方向）。契約の一部。
pub const LOCAL_SIZE_X: u32 = 64;

/// matmul カーネルのワークグループサイズ（X 方向 = 列）。契約の一部。
pub const MATMUL_LOCAL_X: u32 = 16;
/// matmul カーネルのワークグループサイズ（Y 方向 = 行）。契約の一部。
pub const MATMUL_LOCAL_Y: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Add,
    Mul,
    AddRelu,
    Relu,
    Scale,
}

impl Kind {
    fn has_b(self) -> bool {
        matches!(self, Kind::Add | Kind::Mul | Kind::AddRelu)
    }
}

/// 生成する SPIR-V の対象環境。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    /// Vulkan（`Shader` / GLCompute / descriptor set + push constant）。
    Shader,
    /// Level Zero（`Kernel` / 関数引数 + CrossWorkgroup ポインタ）。
    Kernel,
}

impl Target {
    fn builder(self) -> SpirvBuilder {
        match self {
            Self::Shader => SpirvBuilder::new(VERSION_1_3),
            // Level Zero は SPIR-V 1.0 を必ず受け付ける。Kernel 側は 1.3 固有の
            // 機能（StorageBuffer など）を使わない。
            Self::Kernel => SpirvBuilder::for_kernel(VERSION_1_0),
        }
    }

    /// バッファを指すポインタのストレージクラス。
    fn storage(self) -> StorageClass {
        match self {
            Self::Shader => StorageClass::StorageBuffer,
            Self::Kernel => StorageClass::CrossWorkgroup,
        }
    }
}

fn build(kind: Kind, target: Target) -> Vec<u32> {
    let mut b = target.builder();

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let f32t = b.type_f32();

    // バッファのポインタ。Vulkan は std430 の storage buffer
    // （struct { float data[]; }、Block、stride 4）を使う。Level Zero は
    // カーネル引数の `__global float*` をそのまま受け取る。
    let storage = target.storage();
    let (sb_ptr, sb_f32_ptr) = if target == Target::Shader {
        let rt_array = b.type_runtime_array(f32t);
        b.decorate_array_stride(rt_array, 4);
        let sb_struct = b.type_struct(&[rt_array]);
        b.decorate_block(sb_struct);
        b.decorate_member_offset(sb_struct, 0, 0);
        (
            b.type_pointer(storage, sb_struct),
            b.type_pointer(storage, f32t),
        )
    } else {
        let p = b.type_pointer(storage, f32t);
        (p, p)
    };

    // Vulkan の push constant: scale のみ { uint count; float factor; }、他は { uint count; }。
    // Level Zero では引数として渡すため宣言しない。
    let pc = if target == Target::Shader {
        let s = if kind == Kind::Scale {
            let s = b.type_struct(&[u32t, f32t]);
            b.decorate_member_offset(s, 1, 4);
            s
        } else {
            b.type_struct(&[u32t])
        };
        b.decorate_block(s);
        b.decorate_member_offset(s, 0, 0);
        Some((
            b.type_pointer(StorageClass::PushConstant, s),
            b.type_pointer(StorageClass::PushConstant, u32t),
            b.type_pointer(StorageClass::PushConstant, f32t),
        ))
    } else {
        None
    };

    // GlobalInvocationId: uvec3 の Input。Level Zero（Physical64）では
    // 組み込み変数の要素型が size_t = 64 ビットでなければならない。
    let builtin_ty = if target == Target::Kernel {
        b.type_u64()
    } else {
        u32t
    };
    let uvec3 = b.type_vector(builtin_ty, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_scalar_ptr = b.type_pointer(StorageClass::Input, builtin_ty);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let zero_f = b.const_f32(0.0);
    // バッファ内の 1 要素へのポインタ。
    let elem = |b: &mut SpirvBuilder, base: Id, index: Id| -> Id {
        if target == Target::Kernel {
            b.ptr_access_chain(sb_f32_ptr, base, index)
        } else {
            b.access_chain(sb_f32_ptr, base, &[c0, index])
        }
    };

    let gid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(gid_var, BuiltIn::GlobalInvocationId);
    let pc_var = pc.map(|(p, _, _)| b.variable(p, StorageClass::PushConstant));

    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let shader_bufs = (target == Target::Shader).then(|| {
        (
            buffer(&mut b, 0),
            kind.has_b().then(|| buffer(&mut b, 1)),
            buffer(&mut b, 2),
        )
    });

    // Level Zero のカーネル引数: A, (B), Out, count, (factor)。
    let param_types: Vec<Id> = if target == Target::Kernel {
        let mut v = vec![sb_ptr];
        if kind.has_b() {
            v.push(sb_ptr);
        }
        v.push(sb_ptr);
        v.push(u32t);
        if kind == Kind::Scale {
            v.push(f32t);
        }
        v
    } else {
        Vec::new()
    };
    let fn_void = b.type_function(void, &param_types);
    let (main, args) = if target == Target::Kernel {
        b.begin_function_with_params(void, fn_void, &param_types)
    } else {
        (b.begin_function(void, fn_void), Vec::new())
    };

    let (buf_a, buf_b, buf_out) = if target == Target::Kernel {
        let mut it = args.iter().copied();
        let a = it.next().expect("buffer a");
        let b = kind.has_b().then(|| it.next().expect("buffer b"));
        let out = it.next().expect("buffer out");
        (a, b, out)
    } else {
        shader_bufs.expect("shader buffers")
    };

    let entry = b.new_label();
    let then_l = b.new_label();
    let merge_l = b.new_label();
    let count_index = if kind.has_b() { 3 } else { 2 };

    b.place_label(entry);
    let gid_p = b.access_chain(gid_scalar_ptr, gid_var, &[c0]);
    let gid_raw = b.load(builtin_ty, gid_p);
    let gid = if target == Target::Kernel {
        b.uconvert(u32t, gid_raw)
    } else {
        gid_raw
    };
    let count = if target == Target::Kernel {
        args[count_index]
    } else {
        let (_, pc_u32_ptr, _) = pc.expect("push constant");
        let count_p = b.access_chain(pc_u32_ptr, pc_var.expect("pc variable"), &[c0]);
        b.load(u32t, count_p)
    };
    let in_range = b.ult(boolean, gid, count);
    b.selection_merge(merge_l);
    b.branch_conditional(in_range, then_l, merge_l);

    b.place_label(then_l);
    let a_p = elem(&mut b, buf_a, gid);
    let a = b.load(f32t, a_p);
    let result = match kind {
        Kind::Add | Kind::Mul | Kind::AddRelu => {
            let b_p = elem(&mut b, buf_b.expect("binding 1"), gid);
            let bv = b.load(f32t, b_p);
            let sum = if kind == Kind::Mul {
                b.fmul(f32t, a, bv)
            } else {
                b.fadd(f32t, a, bv)
            };
            if kind == Kind::AddRelu {
                let positive = b.ford_greater_than(boolean, sum, zero_f);
                b.select(f32t, positive, sum, zero_f)
            } else {
                sum
            }
        }
        Kind::Relu => {
            let positive = b.ford_greater_than(boolean, a, zero_f);
            b.select(f32t, positive, a, zero_f)
        }
        Kind::Scale => {
            let factor = if target == Target::Kernel {
                args[count_index + 1]
            } else {
                let (_, _, pc_f32_ptr) = pc.expect("push constant");
                let f_p = b.access_chain(pc_f32_ptr, pc_var.expect("pc variable"), &[c1]);
                b.load(f32t, f_p)
            };
            b.fmul(f32t, a, factor)
        }
    };
    let out_p = elem(&mut b, buf_out, gid);
    b.store(out_p, result);
    b.branch(merge_l);

    b.place_label(merge_l);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[gid_var]);
    b.execution_mode_local_size(main, LOCAL_SIZE_X, 1, 1);
    b.finish()
}

fn build_matmul() -> Vec<u32> {
    const T: u32 = MATMUL_LOCAL_X; // タイル幅（16 x 16 正方）
    let mut b = SpirvBuilder::new(VERSION_1_3);

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let f32t = b.type_f32();
    let fn_void = b.type_function(void, &[]);

    // std430 の storage buffer: struct { float data[]; }。
    let rt_array = b.type_runtime_array(f32t);
    b.decorate_array_stride(rt_array, 4);
    let sb_struct = b.type_struct(&[rt_array]);
    b.decorate_block(sb_struct);
    b.decorate_member_offset(sb_struct, 0, 0);
    let sb_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_struct);
    let sb_f32_ptr = b.type_pointer(StorageClass::StorageBuffer, f32t);

    // Push constant: { uint m; uint k; uint n; }（offset 0 / 4 / 8）。
    let pc_struct = b.type_struct(&[u32t, u32t, u32t]);
    b.decorate_block(pc_struct);
    for i in 0..3 {
        b.decorate_member_offset(pc_struct, i, i * 4);
    }
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);

    let uvec3 = b.type_vector(u32t, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    // 共有メモリ: float tile[T * T] を A 用・B 用に 1 つずつ（行優先 [ly * T + lx]）。
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c_t = b.const_u32(T);
    let c_tt = b.const_u32(T * T);
    let c_scope_wg = b.const_u32(2); // Scope::Workgroup
    let c_sem = b.const_u32(0x8 | 0x100); // AcquireRelease | WorkgroupMemory
    let zero_f = b.const_f32(0.0);
    let tile_ty = b.type_array(f32t, c_tt);
    let tile_ptr = b.type_pointer(StorageClass::Workgroup, tile_ty);
    let tile_f32_ptr = b.type_pointer(StorageClass::Workgroup, f32t);
    let tile_a = b.variable(tile_ptr, StorageClass::Workgroup);
    let tile_b = b.variable(tile_ptr, StorageClass::Workgroup);

    let gid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(gid_var, BuiltIn::GlobalInvocationId);
    let lid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(lid_var, BuiltIn::LocalInvocationId);
    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);
    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_a = buffer(&mut b, 0);
    let buf_b = buffer(&mut b, 1);
    let buf_c = buffer(&mut b, 2);

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let header = b.new_label();
    let loop_body = b.new_label();
    let cont = b.new_label();
    let after = b.new_label();
    let store_l = b.new_label();
    let merge_l = b.new_label();
    // ループ搬送値（Phi から前方参照する）。
    let kb_next = b.reserve_value_id();
    let sum_next = b.reserve_value_id();

    // entry: 全呼び出しがバリアに到達する必要があるため、範囲外でも早期終了しない。
    b.place_label(entry);
    let gx_p = b.access_chain(gid_u32_ptr, gid_var, &[c0]);
    let col = b.load(u32t, gx_p);
    let gy_p = b.access_chain(gid_u32_ptr, gid_var, &[c1]);
    let row = b.load(u32t, gy_p);
    let lx_p = b.access_chain(gid_u32_ptr, lid_var, &[c0]);
    let lx = b.load(u32t, lx_p);
    let ly_p = b.access_chain(gid_u32_ptr, lid_var, &[c1]);
    let ly = b.load(u32t, ly_p);
    let m_p = b.access_chain(pc_u32_ptr, pc_var, &[c0]);
    let m = b.load(u32t, m_p);
    let k_p = b.access_chain(pc_u32_ptr, pc_var, &[c1]);
    let k = b.load(u32t, k_p);
    let n_p = b.access_chain(pc_u32_ptr, pc_var, &[c2]);
    let n = b.load(u32t, n_p);
    let row_ok = b.ult(boolean, row, m);
    let col_ok = b.ult(boolean, col, n);
    let row_k = b.imul(u32t, row, k);
    let ly_t = b.imul(u32t, ly, c_t);
    let my_slot = b.iadd(u32t, ly_t, lx); // ly * T + lx
    b.branch(header);

    // header: kb（k 方向のタイル先頭）と sum の Phi、kb < k で継続。
    b.place_label(header);
    let kb = b.phi(u32t, &[(c0, entry), (kb_next, cont)]);
    let sum = b.phi(f32t, &[(zero_f, entry), (sum_next, cont)]);
    let more = b.ult(boolean, kb, k);
    b.loop_merge(after, cont);
    b.branch_conditional(more, loop_body, after);

    // body: タイルを共有メモリへ。範囲外は index 0 を読んで 0 に置換する。
    b.place_label(loop_body);
    let a_col = b.iadd(u32t, kb, lx);
    let a_col_ok = b.ult(boolean, a_col, k);
    let a_ok = b.logical_and(boolean, row_ok, a_col_ok);
    let a_idx = b.iadd(u32t, row_k, a_col);
    let a_safe = b.select(u32t, a_ok, a_idx, c0);
    let a_p = b.access_chain(sb_f32_ptr, buf_a, &[c0, a_safe]);
    let a_raw = b.load(f32t, a_p);
    let a_v = b.select(f32t, a_ok, a_raw, zero_f);
    let sa_p = b.access_chain(tile_f32_ptr, tile_a, &[my_slot]);
    b.store(sa_p, a_v);

    let b_row = b.iadd(u32t, kb, ly);
    let b_row_ok = b.ult(boolean, b_row, k);
    let b_ok = b.logical_and(boolean, b_row_ok, col_ok);
    let b_rn = b.imul(u32t, b_row, n);
    let b_idx = b.iadd(u32t, b_rn, col);
    let b_safe = b.select(u32t, b_ok, b_idx, c0);
    let b_p = b.access_chain(sb_f32_ptr, buf_b, &[c0, b_safe]);
    let b_raw = b.load(f32t, b_p);
    let b_v = b.select(f32t, b_ok, b_raw, zero_f);
    let sb_p = b.access_chain(tile_f32_ptr, tile_b, &[my_slot]);
    b.store(sb_p, b_v);

    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);

    // タイル内の積和を完全展開（k 昇順）: sum += tileA[ly*T + j] * tileB[j*T + lx]。
    let mut acc = sum;
    for j in 0..T {
        let cj = b.const_u32(j);
        let a_off = b.iadd(u32t, ly_t, cj);
        let ap = b.access_chain(tile_f32_ptr, tile_a, &[a_off]);
        let av = b.load(f32t, ap);
        let cjt = b.const_u32(j * T);
        let b_off = b.iadd(u32t, cjt, lx);
        let bp = b.access_chain(tile_f32_ptr, tile_b, &[b_off]);
        let bv = b.load(f32t, bp);
        let prod = b.fmul(f32t, av, bv);
        acc = if j + 1 == T {
            b.fadd_into(sum_next, f32t, acc, prod);
            sum_next
        } else {
            b.fadd(f32t, acc, prod)
        };
    }
    // 次のタイルを書く前に、全員が読み終えるまで待つ。
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    b.branch(cont);

    // continue: kb += T。
    b.place_label(cont);
    b.iadd_into(kb_next, u32t, kb, c_t);
    b.branch(header);

    // after: 範囲内のスレッドだけ C[row*N + col] = sum。
    b.place_label(after);
    let in_range = b.logical_and(boolean, row_ok, col_ok);
    b.selection_merge(merge_l);
    b.branch_conditional(in_range, store_l, merge_l);

    b.place_label(store_l);
    let row_n = b.imul(u32t, row, n);
    let c_idx = b.iadd(u32t, row_n, col);
    let c_p = b.access_chain(sb_f32_ptr, buf_c, &[c0, c_idx]);
    b.store(c_p, sum);
    b.branch(merge_l);

    b.place_label(merge_l);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[gid_var, lid_var]);
    b.execution_mode_local_size(main, MATMUL_LOCAL_X, MATMUL_LOCAL_Y, 1);
    b.finish()
}

/// INT8 行列積（i8 × i8 → i32）の SPIR-V。
///
/// `x` は `[m, k]`、`w` は `[n, k]`、`out` は `[m, n]` の行優先。i8 は 4 バイトずつ
/// u32 に詰めて渡す（呼び出し側でパック）。1 スレッドが 1 出力を担当する素朴な実装で、
/// タイル化はしていない。プッシュ定数は `{ u32 m; u32 n; u32 k; }`。
pub fn matmul_i8_i32() -> Vec<u32> {
    build_matmul_int(8)
}

/// INT4 重み × INT8 活性の行列積（i8 × i4 → i32）の SPIR-V。
///
/// 形とプッシュ定数は [`matmul_i8_i32`] と同じ。重みは 4bit を 8 個ずつ u32 に
/// 詰めて渡す（下位ニブルが先）。活性は INT8 のまま。
pub fn matmul_i4_i32() -> Vec<u32> {
    build_matmul_int(4)
}

/// 16x16 の共有メモリタイルを使う INT8 行列積。
///
/// 契約は [`matmul_i8_i32`] と同じ。`LocalSize = 16, 16, 1` で、
/// ディスパッチは `(ceil(n/16), ceil(m/16), 1)`。範囲外は 0 として扱う。
pub fn matmul_i8_i32_tiled() -> Vec<u32> {
    build_matmul_int_tiled(8)
}

/// 16x16 の共有メモリタイルを使う INT4 重みの行列積。
///
/// 契約は [`matmul_i4_i32`] と同じ。`LocalSize = 16, 16, 1`、ディスパッチは
/// `(ceil(n/16), ceil(m/16), 1)`。
pub fn matmul_i4_i32_tiled() -> Vec<u32> {
    build_matmul_int_tiled(4)
}

fn build_matmul_int_tiled(weight_bits: u32) -> Vec<u32> {
    assert!(
        weight_bits == 4 || weight_bits == 8,
        "weight_bits must be 4 or 8"
    );
    const T: u32 = MATMUL_LOCAL_X;
    let w_per_word = 32 / weight_bits;
    let w_word_shift = w_per_word.trailing_zeros();
    let w_lane_mask = w_per_word - 1;
    let w_lane_shift = weight_bits.trailing_zeros();
    let w_value_mask = if weight_bits == 8 { 0xff } else { 0x0f };
    let w_sign_shift = 32 - weight_bits;
    let mut b = SpirvBuilder::new(VERSION_1_3);

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let i32t = b.type_i32();
    let fn_void = b.type_function(void, &[]);

    // storage buffer: struct { uint data[]; } と struct { int data[]; }。
    let rt_u32 = b.type_runtime_array(u32t);
    b.decorate_array_stride(rt_u32, 4);
    let sb_u32_struct = b.type_struct(&[rt_u32]);
    b.decorate_block(sb_u32_struct);
    b.decorate_member_offset(sb_u32_struct, 0, 0);
    let sb_u32_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_u32_struct);
    let sb_u32_elem_ptr = b.type_pointer(StorageClass::StorageBuffer, u32t);

    let rt_i32 = b.type_runtime_array(i32t);
    b.decorate_array_stride(rt_i32, 4);
    let sb_i32_struct = b.type_struct(&[rt_i32]);
    b.decorate_block(sb_i32_struct);
    b.decorate_member_offset(sb_i32_struct, 0, 0);
    let sb_i32_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_i32_struct);
    let sb_i32_elem_ptr = b.type_pointer(StorageClass::StorageBuffer, i32t);

    // push constant: { uint m; uint n; uint k; }。
    let pc_struct = b.type_struct(&[u32t, u32t, u32t]);
    b.decorate_block(pc_struct);
    for i in 0..3 {
        b.decorate_member_offset(pc_struct, i, i * 4);
    }
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);

    let uvec3 = b.type_vector(u32t, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c24 = b.const_u32(24);
    let c_t = b.const_u32(T);
    let c_tt = b.const_u32(T * T);
    let c_scope_wg = b.const_u32(2); // Scope::Workgroup
    let c_sem = b.const_u32(0x8 | 0x100); // AcquireRelease | WorkgroupMemory
    let mask = b.const_u32(0xff);
    let zero = b.const_i32(0);
    let c_w_word = b.const_u32(w_word_shift);
    let c_w_lane_mask = b.const_u32(w_lane_mask);
    let c_w_lane_shift = b.const_u32(w_lane_shift);
    let c_w_mask = b.const_u32(w_value_mask);
    let c_w_sign = b.const_u32(w_sign_shift);

    // 共有メモリ: i32 tile[T * T] を A 用・B 用に 1 つずつ（行優先 [ly * T + lx]）。
    let tile_ty = b.type_array(i32t, c_tt);
    let tile_ptr = b.type_pointer(StorageClass::Workgroup, tile_ty);
    let tile_i32_ptr = b.type_pointer(StorageClass::Workgroup, i32t);
    let tile_a = b.variable(tile_ptr, StorageClass::Workgroup);
    let tile_b = b.variable(tile_ptr, StorageClass::Workgroup);

    let gid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(gid_var, BuiltIn::GlobalInvocationId);
    let lid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(lid_var, BuiltIn::LocalInvocationId);
    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);
    let buffer_u32 = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_u32_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_x = buffer_u32(&mut b, 0);
    let buf_w = buffer_u32(&mut b, 1);
    let buf_out = {
        let v = b.variable(sb_i32_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, 2);
        v
    };

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let header = b.new_label();
    let loop_body = b.new_label();
    let cont = b.new_label();
    let after = b.new_label();
    let store_l = b.new_label();
    let merge_l = b.new_label();
    let kb_next = b.reserve_value_id();
    let sum_next = b.reserve_value_id();

    b.place_label(entry);
    let gx_p = b.access_chain(gid_u32_ptr, gid_var, &[c0]);
    let col = b.load(u32t, gx_p);
    let gy_p = b.access_chain(gid_u32_ptr, gid_var, &[c1]);
    let row = b.load(u32t, gy_p);
    let lx_p = b.access_chain(gid_u32_ptr, lid_var, &[c0]);
    let lx = b.load(u32t, lx_p);
    let ly_p = b.access_chain(gid_u32_ptr, lid_var, &[c1]);
    let ly = b.load(u32t, ly_p);
    let m_p = b.access_chain(pc_u32_ptr, pc_var, &[c0]);
    let m = b.load(u32t, m_p);
    let n_p = b.access_chain(pc_u32_ptr, pc_var, &[c1]);
    let n = b.load(u32t, n_p);
    let k_p = b.access_chain(pc_u32_ptr, pc_var, &[c2]);
    let k = b.load(u32t, k_p);
    let row_ok = b.ult(boolean, row, m);
    let col_ok = b.ult(boolean, col, n);
    let row_k = b.imul(u32t, row, k);
    let col_k = b.imul(u32t, col, k);
    let ly_t = b.imul(u32t, ly, c_t);
    let my_slot = b.iadd(u32t, ly_t, lx);
    b.branch(header);

    // header: kb（k 方向のタイル先頭）と sum の Phi、kb < k で継続。
    b.place_label(header);
    let kb = b.phi(u32t, &[(c0, entry), (kb_next, cont)]);
    let sum = b.phi(i32t, &[(zero, entry), (sum_next, cont)]);
    let more = b.ult(boolean, kb, k);
    b.loop_merge(after, cont);
    b.branch_conditional(more, loop_body, after);

    b.place_label(loop_body);
    // A タイル: row 行の kb..kb+T 列。
    let a_col = b.iadd(u32t, kb, lx);
    let a_col_ok = b.ult(boolean, a_col, k);
    let a_ok = b.logical_and(boolean, row_ok, a_col_ok);
    let a_line = b.iadd(u32t, row_k, a_col);
    let a_safe = b.select(u32t, a_ok, a_line, c0);
    let x_word = b.shift_right_logical(u32t, a_safe, c2);
    let x_lane = b.bitwise_and(u32t, a_safe, c3);
    let x_shift = b.shift_left_logical(u32t, x_lane, c3);
    let xp = b.access_chain(sb_u32_elem_ptr, buf_x, &[c0, x_word]);
    let xw = b.load(u32t, xp);
    let xb = {
        let shifted = b.shift_right_logical(u32t, xw, x_shift);
        b.bitwise_and(u32t, shifted, mask)
    };
    let xi = b.bitcast(i32t, xb);
    let xi = b.shift_left_logical(i32t, xi, c24);
    let xi = b.shift_right_arithmetic(i32t, xi, c24);
    let xi = b.select(i32t, a_ok, xi, zero);
    let sa_p = b.access_chain(tile_i32_ptr, tile_a, &[my_slot]);
    b.store(sa_p, xi);

    // B タイル: col 行（重みの出力次元）の kb..kb+T 列。
    let b_row = b.iadd(u32t, kb, ly);
    let b_row_ok = b.ult(boolean, b_row, k);
    let b_ok = b.logical_and(boolean, b_row_ok, col_ok);
    let w_line = b.iadd(u32t, col_k, b_row);
    let w_safe = b.select(u32t, b_ok, w_line, c0);
    let w_word = b.shift_right_logical(u32t, w_safe, c_w_word);
    let w_lane = b.bitwise_and(u32t, w_safe, c_w_lane_mask);
    let w_shift = b.shift_left_logical(u32t, w_lane, c_w_lane_shift);
    let wp = b.access_chain(sb_u32_elem_ptr, buf_w, &[c0, w_word]);
    let ww = b.load(u32t, wp);
    let wb = {
        let shifted = b.shift_right_logical(u32t, ww, w_shift);
        b.bitwise_and(u32t, shifted, c_w_mask)
    };
    let wi = b.bitcast(i32t, wb);
    let wi = b.shift_left_logical(i32t, wi, c_w_sign);
    let wi = b.shift_right_arithmetic(i32t, wi, c_w_sign);
    let wi = b.select(i32t, b_ok, wi, zero);
    let sb_p = b.access_chain(tile_i32_ptr, tile_b, &[my_slot]);
    b.store(sb_p, wi);

    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);

    let mut acc = sum;
    for j in 0..T {
        let cj = b.const_u32(j);
        let a_off = b.iadd(u32t, ly_t, cj);
        let ap = b.access_chain(tile_i32_ptr, tile_a, &[a_off]);
        let av = b.load(i32t, ap);
        let cjt = b.const_u32(j * T);
        let b_off = b.iadd(u32t, cjt, lx);
        let bp = b.access_chain(tile_i32_ptr, tile_b, &[b_off]);
        let bv = b.load(i32t, bp);
        let prod = b.imul(i32t, av, bv);
        acc = if j + 1 == T {
            b.iadd_into(sum_next, i32t, acc, prod);
            sum_next
        } else {
            b.iadd(i32t, acc, prod)
        };
    }
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    b.branch(cont);

    b.place_label(cont);
    b.iadd_into(kb_next, u32t, kb, c_t);
    b.branch(header);

    b.place_label(after);
    let in_range = b.logical_and(boolean, row_ok, col_ok);
    b.selection_merge(merge_l);
    b.branch_conditional(in_range, store_l, merge_l);

    b.place_label(store_l);
    let row_n = b.imul(u32t, row, n);
    let out_idx = b.iadd(u32t, row_n, col);
    let out_p = b.access_chain(sb_i32_elem_ptr, buf_out, &[c0, out_idx]);
    b.store(out_p, sum);
    b.branch(merge_l);

    b.place_label(merge_l);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[gid_var, lid_var]);
    b.execution_mode_local_size(main, MATMUL_LOCAL_X, MATMUL_LOCAL_Y, 1);
    b.finish()
}

/// 行ごとの softmax の SPIR-V。
///
/// `x` は `[rows, cols]`、`out` も同じ。1 呼び出しが 1 行を担当し、
/// `LocalSize = 64, 1, 1`、ディスパッチは `ceil(rows/64)`。
/// プッシュ定数は `{ u32 rows; u32 cols; }`（8 バイト）。
pub fn softmax_f32() -> Vec<u32> {
    const L: u32 = LOCAL_SIZE_X;
    let mut b = SpirvBuilder::new(VERSION_1_3);
    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let f32t = b.type_f32();
    let fn_void = b.type_function(void, &[]);

    let rt = b.type_runtime_array(f32t);
    b.decorate_array_stride(rt, 4);
    let sb_struct = b.type_struct(&[rt]);
    b.decorate_block(sb_struct);
    b.decorate_member_offset(sb_struct, 0, 0);
    let sb_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_struct);
    let sb_f32_ptr = b.type_pointer(StorageClass::StorageBuffer, f32t);

    let pc_struct = b.type_struct(&[u32t, u32t]);
    b.decorate_block(pc_struct);
    for i in 0..2 {
        b.decorate_member_offset(pc_struct, i, i * 4);
    }
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);

    let uvec3 = b.type_vector(u32t, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c_l = b.const_u32(L);
    let c_lp = b.const_u32(L);
    let c_scope_wg = b.const_u32(2); // Scope::Workgroup
    let c_sem = b.const_u32(0x8 | 0x100); // AcquireRelease | WorkgroupMemory
    let zero_f = b.const_f32(0.0);
    let neg_inf = b.const_f32(f32::NEG_INFINITY);
    let glsl = b.ext_inst_import("GLSL.std.450");

    let scratch_ty = b.type_array(f32t, c_lp);
    let scratch_ptr = b.type_pointer(StorageClass::Workgroup, scratch_ty);
    let scratch_f32_ptr = b.type_pointer(StorageClass::Workgroup, f32t);
    let scratch = b.variable(scratch_ptr, StorageClass::Workgroup);

    let wg_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(wg_var, BuiltIn::WorkgroupId);
    let lid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(lid_var, BuiltIn::LocalInvocationId);
    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);
    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_x = buffer(&mut b, 0);
    let buf_out = buffer(&mut b, 1);

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let max_header = b.new_label();
    let max_body = b.new_label();
    let max_cont = b.new_label();
    let max_after = b.new_label();
    let sum_pre = b.new_label();
    let sum_header = b.new_label();
    let sum_body = b.new_label();
    let sum_cont = b.new_label();
    let sum_after = b.new_label();
    let write_pre = b.new_label();
    let write_header = b.new_label();
    let write_body = b.new_label();
    let write_cont = b.new_label();
    let write_after = b.new_label();
    let max_next = b.reserve_value_id();
    let sum_next = b.reserve_value_id();
    let c1_next = b.reserve_value_id();
    let c2_next = b.reserve_value_id();
    let c3_next = b.reserve_value_id();

    b.place_label(entry);
    let wgx_p = b.access_chain(gid_u32_ptr, wg_var, &[c0]);
    let row = b.load(u32t, wgx_p);
    let lx_p = b.access_chain(gid_u32_ptr, lid_var, &[c0]);
    let lid = b.load(u32t, lx_p);
    let cols_p = b.access_chain(pc_u32_ptr, pc_var, &[c1]);
    let cols = b.load(u32t, cols_p);
    let row_base = b.imul(u32t, row, cols);

    // 行内の最大値: 各スレッドが lid, lid+L, ... を担当する。
    b.branch(max_header);
    b.place_label(max_header);
    let c = b.phi(u32t, &[(lid, entry), (c1_next, max_cont)]);
    let m = b.phi(f32t, &[(neg_inf, entry), (max_next, max_cont)]);
    let more = b.ult(boolean, c, cols);
    b.loop_merge(max_after, max_cont);
    b.branch_conditional(more, max_body, max_after);

    b.place_label(max_body);
    let idx = b.iadd(u32t, row_base, c);
    let xp = b.access_chain(sb_f32_ptr, buf_x, &[c0, idx]);
    let v = b.load(f32t, xp);
    let gt = b.ford_greater_than(boolean, v, m);
    b.select_into(max_next, f32t, gt, v, m);
    b.branch(max_cont);

    b.place_label(max_cont);
    b.iadd_into(c1_next, u32t, c, c_l);
    b.branch(max_header);

    b.place_label(max_after);
    let slot = b.access_chain(scratch_f32_ptr, scratch, &[lid]);
    b.store(slot, m);
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    let mut stride = L / 2;
    while stride > 0 {
        let c_stride = b.const_u32(stride);
        let cond = b.ult(boolean, lid, c_stride);
        let body_l = b.new_label();
        let merge_l = b.new_label();
        b.selection_merge(merge_l);
        b.branch_conditional(cond, body_l, merge_l);
        b.place_label(body_l);
        let a_p = b.access_chain(scratch_f32_ptr, scratch, &[lid]);
        let a = b.load(f32t, a_p);
        let hi = b.iadd(u32t, lid, c_stride);
        let b_p = b.access_chain(scratch_f32_ptr, scratch, &[hi]);
        let bv = b.load(f32t, b_p);
        let gt = b.ford_greater_than(boolean, a, bv);
        let best = b.select(f32t, gt, a, bv);
        b.store(a_p, best);
        b.branch(merge_l);
        b.place_label(merge_l);
        b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
        stride /= 2;
    }
    let zero_p = b.access_chain(scratch_f32_ptr, scratch, &[c0]);
    let row_max = b.load(f32t, zero_p);
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);

    // 指数の和。reduction で挿入されるブロックとヘッダの間に
    // preheader を置き、phi の前任ブロックを一意にする。
    b.branch(sum_pre);
    b.place_label(sum_pre);
    b.branch(sum_header);
    b.place_label(sum_header);
    let c2 = b.phi(u32t, &[(lid, sum_pre), (c2_next, sum_cont)]);
    let sum = b.phi(f32t, &[(zero_f, sum_pre), (sum_next, sum_cont)]);
    let more2 = b.ult(boolean, c2, cols);
    b.loop_merge(sum_after, sum_cont);
    b.branch_conditional(more2, sum_body, sum_after);

    b.place_label(sum_body);
    let idx2 = b.iadd(u32t, row_base, c2);
    let xp2 = b.access_chain(sb_f32_ptr, buf_x, &[c0, idx2]);
    let v2 = b.load(f32t, xp2);
    let shifted = b.fsub(f32t, v2, row_max);
    let e = b.ext_inst(f32t, glsl, crate::spirv::GLSL_EXP, &[shifted]);
    b.fadd_into(sum_next, f32t, sum, e);
    b.branch(sum_cont);

    b.place_label(sum_cont);
    b.iadd_into(c2_next, u32t, c2, c_l);
    b.branch(sum_header);

    b.place_label(sum_after);
    let slot2 = b.access_chain(scratch_f32_ptr, scratch, &[lid]);
    b.store(slot2, sum);
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    let mut stride = L / 2;
    while stride > 0 {
        let c_stride = b.const_u32(stride);
        let cond = b.ult(boolean, lid, c_stride);
        let body_l = b.new_label();
        let merge_l = b.new_label();
        b.selection_merge(merge_l);
        b.branch_conditional(cond, body_l, merge_l);
        b.place_label(body_l);
        let a_p = b.access_chain(scratch_f32_ptr, scratch, &[lid]);
        let a = b.load(f32t, a_p);
        let hi = b.iadd(u32t, lid, c_stride);
        let b_p = b.access_chain(scratch_f32_ptr, scratch, &[hi]);
        let bv = b.load(f32t, b_p);
        let total = b.fadd(f32t, a, bv);
        b.store(a_p, total);
        b.branch(merge_l);
        b.place_label(merge_l);
        b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
        stride /= 2;
    }
    let zero_p2 = b.access_chain(scratch_f32_ptr, scratch, &[c0]);
    let row_sum = b.load(f32t, zero_p2);
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);

    // 正規化して書き出す。preheader で前任ブロックを一意にする。
    b.branch(write_pre);
    b.place_label(write_pre);
    b.branch(write_header);
    b.place_label(write_header);
    let c3 = b.phi(u32t, &[(lid, write_pre), (c3_next, write_cont)]);
    let more3 = b.ult(boolean, c3, cols);
    b.loop_merge(write_after, write_cont);
    b.branch_conditional(more3, write_body, write_after);

    b.place_label(write_body);
    let idx3 = b.iadd(u32t, row_base, c3);
    let xp3 = b.access_chain(sb_f32_ptr, buf_x, &[c0, idx3]);
    let v3 = b.load(f32t, xp3);
    let shifted3 = b.fsub(f32t, v3, row_max);
    let e3 = b.ext_inst(f32t, glsl, crate::spirv::GLSL_EXP, &[shifted3]);
    let norm = b.fdiv(f32t, e3, row_sum);
    let op = b.access_chain(sb_f32_ptr, buf_out, &[c0, idx3]);
    b.store(op, norm);
    b.branch(write_cont);

    b.place_label(write_cont);
    b.iadd_into(c3_next, u32t, c3, c_l);
    b.branch(write_header);

    b.place_label(write_after);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[wg_var, lid_var]);
    b.execution_mode_local_size(main, L, 1, 1);
    b.finish()
}

/// 行ごとの RMSNorm の SPIR-V。
///
/// `x` は `[rows, cols]`、`weight` は `[cols]`、`out` は `[rows, cols]`。
/// `out = x / sqrt(mean(x^2) + eps) * weight`。
/// 1 呼び出しが 1 行を担当し、`LocalSize = 64, 1, 1`、ディスパッチは `ceil(rows/64)`。
/// プッシュ定数は `{ u32 rows; u32 cols; float eps; }`（12 バイト）。
pub fn rms_norm_f32() -> Vec<u32> {
    const L: u32 = LOCAL_SIZE_X;
    let mut b = SpirvBuilder::new(VERSION_1_3);
    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let f32t = b.type_f32();
    let fn_void = b.type_function(void, &[]);

    let rt = b.type_runtime_array(f32t);
    b.decorate_array_stride(rt, 4);
    let sb_struct = b.type_struct(&[rt]);
    b.decorate_block(sb_struct);
    b.decorate_member_offset(sb_struct, 0, 0);
    let sb_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_struct);
    let sb_f32_ptr = b.type_pointer(StorageClass::StorageBuffer, f32t);

    let pc_struct = b.type_struct(&[u32t, u32t, f32t]);
    b.decorate_block(pc_struct);
    for i in 0..3 {
        b.decorate_member_offset(pc_struct, i, i * 4);
    }
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);
    let pc_f32_ptr = b.type_pointer(StorageClass::PushConstant, f32t);

    let uvec3 = b.type_vector(u32t, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c_l = b.const_u32(L);
    let c_scope_wg = b.const_u32(2); // Scope::Workgroup
    let c_sem = b.const_u32(0x8 | 0x100); // AcquireRelease | WorkgroupMemory
    let one_f = b.const_f32(1.0);
    let zero_f = b.const_f32(0.0);
    let glsl = b.ext_inst_import("GLSL.std.450");

    let scratch_ty = b.type_array(f32t, c_l);
    let scratch_ptr = b.type_pointer(StorageClass::Workgroup, scratch_ty);
    let scratch_f32_ptr = b.type_pointer(StorageClass::Workgroup, f32t);
    let scratch = b.variable(scratch_ptr, StorageClass::Workgroup);

    let wg_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(wg_var, BuiltIn::WorkgroupId);
    let lid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(lid_var, BuiltIn::LocalInvocationId);
    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);
    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_x = buffer(&mut b, 0);
    let buf_w = buffer(&mut b, 1);
    let buf_out = buffer(&mut b, 2);

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let sum_header = b.new_label();
    let sum_body = b.new_label();
    let sum_cont = b.new_label();
    let sum_after = b.new_label();
    let write_pre = b.new_label();
    let write_header = b.new_label();
    let write_body = b.new_label();
    let write_cont = b.new_label();
    let write_after = b.new_label();
    let sum_next = b.reserve_value_id();
    let c1_next = b.reserve_value_id();
    let c2_next = b.reserve_value_id();

    b.place_label(entry);
    let wgx_p = b.access_chain(gid_u32_ptr, wg_var, &[c0]);
    let row = b.load(u32t, wgx_p);
    let lx_p = b.access_chain(gid_u32_ptr, lid_var, &[c0]);
    let lid = b.load(u32t, lx_p);
    let cols_p = b.access_chain(pc_u32_ptr, pc_var, &[c1]);
    let cols = b.load(u32t, cols_p);
    let eps_p = b.access_chain(pc_f32_ptr, pc_var, &[c2]);
    let eps = b.load(f32t, eps_p);
    let row_base = b.imul(u32t, row, cols);

    b.branch(sum_header);
    b.place_label(sum_header);
    let c = b.phi(u32t, &[(lid, entry), (c1_next, sum_cont)]);
    let sum = b.phi(f32t, &[(zero_f, entry), (sum_next, sum_cont)]);
    let more = b.ult(boolean, c, cols);
    b.loop_merge(sum_after, sum_cont);
    b.branch_conditional(more, sum_body, sum_after);

    b.place_label(sum_body);
    let idx = b.iadd(u32t, row_base, c);
    let xp = b.access_chain(sb_f32_ptr, buf_x, &[c0, idx]);
    let v = b.load(f32t, xp);
    let sq = b.fmul(f32t, v, v);
    b.fadd_into(sum_next, f32t, sum, sq);
    b.branch(sum_cont);

    b.place_label(sum_cont);
    b.iadd_into(c1_next, u32t, c, c_l);
    b.branch(sum_header);

    b.place_label(sum_after);
    let slot = b.access_chain(scratch_f32_ptr, scratch, &[lid]);
    b.store(slot, sum);
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    let mut stride = L / 2;
    while stride > 0 {
        let c_stride = b.const_u32(stride);
        let cond = b.ult(boolean, lid, c_stride);
        let body_l = b.new_label();
        let merge_l = b.new_label();
        b.selection_merge(merge_l);
        b.branch_conditional(cond, body_l, merge_l);
        b.place_label(body_l);
        let a_p = b.access_chain(scratch_f32_ptr, scratch, &[lid]);
        let a = b.load(f32t, a_p);
        let hi = b.iadd(u32t, lid, c_stride);
        let b_p = b.access_chain(scratch_f32_ptr, scratch, &[hi]);
        let bv = b.load(f32t, b_p);
        let total = b.fadd(f32t, a, bv);
        b.store(a_p, total);
        b.branch(merge_l);
        b.place_label(merge_l);
        b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
        stride /= 2;
    }
    let zero_p = b.access_chain(scratch_f32_ptr, scratch, &[c0]);
    let row_sum = b.load(f32t, zero_p);
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    let cols_f = b.convert_u_to_f(f32t, cols);
    let mean = b.fdiv(f32t, row_sum, cols_f);
    let denom = b.fadd(f32t, mean, eps);
    let root = b.ext_inst(f32t, glsl, crate::spirv::GLSL_SQRT, &[denom]);
    let inv = b.fdiv(f32t, one_f, root);

    b.branch(write_pre);
    b.place_label(write_pre);
    b.branch(write_header);
    b.place_label(write_header);
    let c2v = b.phi(u32t, &[(lid, write_pre), (c2_next, write_cont)]);
    let more2 = b.ult(boolean, c2v, cols);
    b.loop_merge(write_after, write_cont);
    b.branch_conditional(more2, write_body, write_after);

    b.place_label(write_body);
    let idx2 = b.iadd(u32t, row_base, c2v);
    let xp2 = b.access_chain(sb_f32_ptr, buf_x, &[c0, idx2]);
    let v2 = b.load(f32t, xp2);
    let wp = b.access_chain(sb_f32_ptr, buf_w, &[c0, c2v]);
    let w = b.load(f32t, wp);
    let scaled = b.fmul(f32t, v2, inv);
    let out_v = b.fmul(f32t, scaled, w);
    let op = b.access_chain(sb_f32_ptr, buf_out, &[c0, idx2]);
    b.store(op, out_v);
    b.branch(write_cont);

    b.place_label(write_cont);
    b.iadd_into(c2_next, u32t, c2v, c_l);
    b.branch(write_header);

    b.place_label(write_after);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[wg_var, lid_var]);
    b.execution_mode_local_size(main, L, 1, 1);
    b.finish()
}

fn build_matmul_int(weight_bits: u32) -> Vec<u32> {
    assert!(
        weight_bits == 4 || weight_bits == 8,
        "weight_bits must be 4 or 8"
    );
    let w_per_word = 32 / weight_bits;
    let w_word_shift = w_per_word.trailing_zeros();
    let w_lane_mask = w_per_word - 1;
    let w_lane_shift = weight_bits.trailing_zeros();
    let w_value_mask = if weight_bits == 8 { 0xff } else { 0x0f };
    let w_sign_shift = 32 - weight_bits;
    let mut b = SpirvBuilder::new(VERSION_1_3);

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let i32t = b.type_i32();
    let fn_void = b.type_function(void, &[]);

    // storage buffer: struct { uint data[]; } と struct { int data[]; }。
    let rt_u32 = b.type_runtime_array(u32t);
    b.decorate_array_stride(rt_u32, 4);
    let sb_u32_struct = b.type_struct(&[rt_u32]);
    b.decorate_block(sb_u32_struct);
    b.decorate_member_offset(sb_u32_struct, 0, 0);
    let sb_u32_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_u32_struct);
    let sb_u32_elem_ptr = b.type_pointer(StorageClass::StorageBuffer, u32t);

    let rt_i32 = b.type_runtime_array(i32t);
    b.decorate_array_stride(rt_i32, 4);
    let sb_i32_struct = b.type_struct(&[rt_i32]);
    b.decorate_block(sb_i32_struct);
    b.decorate_member_offset(sb_i32_struct, 0, 0);
    let sb_i32_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_i32_struct);
    let sb_i32_elem_ptr = b.type_pointer(StorageClass::StorageBuffer, i32t);

    // push constant: { uint m; uint n; uint k; }。
    let pc_struct = b.type_struct(&[u32t, u32t, u32t]);
    b.decorate_block(pc_struct);
    for i in 0..3 {
        b.decorate_member_offset(pc_struct, i, i * 4);
    }
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);

    let uvec3 = b.type_vector(u32t, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c24 = b.const_u32(24);
    let mask = b.const_u32(0xff);
    let zero = b.const_i32(0);
    let c_w_word = b.const_u32(w_word_shift);
    let c_w_lane_mask = b.const_u32(w_lane_mask);
    let c_w_lane_shift = b.const_u32(w_lane_shift);
    let c_w_mask = b.const_u32(w_value_mask);
    let c_w_sign = b.const_u32(w_sign_shift);

    let gid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(gid_var, BuiltIn::GlobalInvocationId);
    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);
    let buffer_u32 = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_u32_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_x = buffer_u32(&mut b, 0);
    let buf_w = buffer_u32(&mut b, 1);
    let buf_out = {
        let v = b.variable(sb_i32_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, 2);
        v
    };

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let header = b.new_label();
    let loop_body = b.new_label();
    let cont = b.new_label();
    let after = b.new_label();
    let store_l = b.new_label();
    let merge_l = b.new_label();
    let c_next = b.reserve_value_id();
    let sum_next = b.reserve_value_id();

    b.place_label(entry);
    let gx_p = b.access_chain(gid_u32_ptr, gid_var, &[c0]);
    let idx = b.load(u32t, gx_p);
    let m_p = b.access_chain(pc_u32_ptr, pc_var, &[c0]);
    let m = b.load(u32t, m_p);
    let n_p = {
        let c1 = b.const_u32(1);
        b.access_chain(pc_u32_ptr, pc_var, &[c1])
    };
    let n = b.load(u32t, n_p);
    let k_p = {
        let c2v = b.const_u32(2);
        b.access_chain(pc_u32_ptr, pc_var, &[c2v])
    };
    let k = b.load(u32t, k_p);
    let total = b.imul(u32t, m, n);
    let in_range = b.ult(boolean, idx, total);
    let safe_idx = b.select(u32t, in_range, idx, c0);
    let row = b.udiv(u32t, safe_idx, n);
    let col = b.umod(u32t, safe_idx, n);
    let x_base = b.imul(u32t, row, k);
    let w_base = b.imul(u32t, col, k);
    b.branch(header);

    b.place_label(header);
    let c = b.phi(u32t, &[(c0, entry), (c_next, cont)]);
    let sum = b.phi(i32t, &[(zero, entry), (sum_next, cont)]);
    let more = b.ult(boolean, c, k);
    b.loop_merge(after, cont);
    b.branch_conditional(more, loop_body, after);

    b.place_label(loop_body);
    // x の 1 バイトを取り出す。
    let x_line = b.iadd(u32t, x_base, c);
    let x_word = b.shift_right_logical(u32t, x_line, c2);
    let x_lane = b.bitwise_and(u32t, x_line, c3);
    let x_shift = b.shift_left_logical(u32t, x_lane, c3);
    let xp = b.access_chain(sb_u32_elem_ptr, buf_x, &[c0, x_word]);
    let xw = b.load(u32t, xp);
    let xb = {
        let shifted = b.shift_right_logical(u32t, xw, x_shift);
        b.bitwise_and(u32t, shifted, mask)
    };
    let xi = b.bitcast(i32t, xb);
    let xi_shifted = b.shift_left_logical(i32t, xi, c24);
    let xi = b.shift_right_arithmetic(i32t, xi_shifted, c24);

    // w の 1 値を取り出す（INT8 は 1 バイト、INT4 はニブル）。
    let w_line = b.iadd(u32t, w_base, c);
    let w_word = b.shift_right_logical(u32t, w_line, c_w_word);
    let w_lane = b.bitwise_and(u32t, w_line, c_w_lane_mask);
    let w_shift = b.shift_left_logical(u32t, w_lane, c_w_lane_shift);
    let wp = b.access_chain(sb_u32_elem_ptr, buf_w, &[c0, w_word]);
    let ww = b.load(u32t, wp);
    let wb = {
        let shifted = b.shift_right_logical(u32t, ww, w_shift);
        b.bitwise_and(u32t, shifted, c_w_mask)
    };
    let wi = b.bitcast(i32t, wb);
    let wi_shifted = b.shift_left_logical(i32t, wi, c_w_sign);
    let wi = b.shift_right_arithmetic(i32t, wi_shifted, c_w_sign);

    let prod = b.imul(i32t, xi, wi);
    b.iadd_into(sum_next, i32t, sum, prod);
    b.branch(cont);

    b.place_label(cont);
    {
        let c1 = b.const_u32(1);
        b.iadd_into(c_next, u32t, c, c1);
    }
    b.branch(header);

    b.place_label(after);
    b.selection_merge(merge_l);
    b.branch_conditional(in_range, store_l, merge_l);

    b.place_label(store_l);
    let out_p = b.access_chain(sb_i32_elem_ptr, buf_out, &[c0, safe_idx]);
    b.store(out_p, sum);
    b.branch(merge_l);

    b.place_label(merge_l);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[gid_var]);
    b.execution_mode_local_size(main, LOCAL_SIZE_X, 1, 1);
    b.finish()
}

/// 32x32 タイル版 matmul のワークグループサイズ（X/Y とも。各スレッドが 2x2 出力）。
pub const MATMUL32_LOCAL: u32 = 16;
/// 32x32 タイル版 matmul のワークグループあたりの出力タイル辺長。
pub const MATMUL32_TILE: u32 = 32;
/// 32x32 タイル版 matmul の k 方向ステップ（既定値）。
pub const MATMUL32_BK: u32 = 16;

fn build_matmul32() -> Vec<u32> {
    build_matmul32_impl(false, Target::Shader, MATMUL32_BK)
}

/// `fused` が真なら binding 2 = bias、binding 3 = C で `relu(sum + bias[col])` を書く。
/// `target` が [`Target::Kernel`] のときは引数を `(A, B, C, m, k, n)` の 6 つにする
/// （融合版は Vulkan 専用）。`bk` は k 方向のタイル幅。
fn build_matmul32_impl(fused: bool, target: Target, bk: u32) -> Vec<u32> {
    const L: u32 = MATMUL32_LOCAL;
    const TILE: u32 = MATMUL32_TILE;
    assert!(bk > 0 && bk <= TILE, "matmul32: BK must be in 1..=TILE");
    assert!(!(fused && target == Target::Kernel));
    let mut b = target.builder();

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let f32t = b.type_f32();

    let storage = target.storage();
    let (sb_ptr, sb_f32_ptr) = if target == Target::Shader {
        let rt_array = b.type_runtime_array(f32t);
        b.decorate_array_stride(rt_array, 4);
        let sb_struct = b.type_struct(&[rt_array]);
        b.decorate_block(sb_struct);
        b.decorate_member_offset(sb_struct, 0, 0);
        (
            b.type_pointer(storage, sb_struct),
            b.type_pointer(storage, f32t),
        )
    } else {
        let p = b.type_pointer(storage, f32t);
        (p, p)
    };

    // Vulkan の push constant は { uint m; uint k; uint n; }（offset 0 / 4 / 8）。
    // Level Zero では関数引数として受ける。
    let pc = if target == Target::Shader {
        let s = b.type_struct(&[u32t, u32t, u32t]);
        b.decorate_block(s);
        for i in 0..3 {
            b.decorate_member_offset(s, i, i * 4);
        }
        Some((
            b.type_pointer(StorageClass::PushConstant, s),
            b.type_pointer(StorageClass::PushConstant, u32t),
        ))
    } else {
        None
    };

    // Level Zero（Physical64）では組み込み変数の要素型が size_t = 64 ビット。
    let builtin_ty = if target == Target::Kernel {
        b.type_u64()
    } else {
        u32t
    };
    let uvec3 = b.type_vector(builtin_ty, 3);
    let vec_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let in_scalar_ptr = b.type_pointer(StorageClass::Input, builtin_ty);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c8 = b.const_u32(8);
    let c_l = b.const_u32(L);
    let c_bk = b.const_u32(bk);
    let c_tile = b.const_u32(TILE);
    // バッファ内の 1 要素へのポインタ。
    let elem = |b: &mut SpirvBuilder, base: Id, index: Id| -> Id {
        if target == Target::Kernel {
            b.ptr_access_chain(sb_f32_ptr, base, index)
        } else {
            b.access_chain(sb_f32_ptr, base, &[c0, index])
        }
    };
    let c_scope_wg = b.const_u32(2); // Scope::Workgroup
    let c_sem = b.const_u32(0x8 | 0x100); // AcquireRelease | WorkgroupMemory
    let zero_f = b.const_f32(0.0);
    // 共有メモリ: A[TILE][BK] と B[BK][TILE]（行優先）。
    let c_sh = b.const_u32(TILE * bk);
    let tile_ty = b.type_array(f32t, c_sh);
    let tile_ptr = b.type_pointer(StorageClass::Workgroup, tile_ty);
    let tile_f32_ptr = b.type_pointer(StorageClass::Workgroup, f32t);
    let tile_a = b.variable(tile_ptr, StorageClass::Workgroup);
    let tile_b = b.variable(tile_ptr, StorageClass::Workgroup);

    let wg_var = b.variable(vec_ptr, StorageClass::Input);
    b.decorate_builtin(wg_var, BuiltIn::WorkgroupId);
    let lid_var = b.variable(vec_ptr, StorageClass::Input);
    b.decorate_builtin(lid_var, BuiltIn::LocalInvocationId);
    let pc_var = pc.map(|(p, _)| b.variable(p, StorageClass::PushConstant));
    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let shader_bufs = (target == Target::Shader).then(|| {
        let a = buffer(&mut b, 0);
        let b_buf = buffer(&mut b, 1);
        let (bias, c) = if fused {
            let bias = buffer(&mut b, 2);
            (Some(bias), buffer(&mut b, 3))
        } else {
            (None, buffer(&mut b, 2))
        };
        (a, b_buf, bias, c)
    });

    // Level Zero のカーネル引数: A, B, C, m, k, n。
    let param_types: Vec<Id> = if target == Target::Kernel {
        vec![sb_ptr, sb_ptr, sb_ptr, u32t, u32t, u32t]
    } else {
        Vec::new()
    };
    let fn_void = b.type_function(void, &param_types);
    let (main, args) = if target == Target::Kernel {
        b.begin_function_with_params(void, fn_void, &param_types)
    } else {
        (b.begin_function(void, fn_void), Vec::new())
    };
    let (buf_a, buf_b, buf_bias, buf_c) = match shader_bufs {
        Some(bufs) => bufs,
        None => (args[0], args[1], None, args[2]),
    };

    let entry = b.new_label();
    let header = b.new_label();
    let loop_body = b.new_label();
    let cont = b.new_label();
    let after = b.new_label();
    let kb_next = b.reserve_value_id();
    let sum_next: [Id; 4] = std::array::from_fn(|_| b.reserve_value_id());

    // entry: 全スレッドがバリアに到達する必要があるので早期終了しない。
    b.place_label(entry);
    let wx_p = b.access_chain(in_scalar_ptr, wg_var, &[c0]);
    let wx = b.load(builtin_ty, wx_p);
    let wy_p = b.access_chain(in_scalar_ptr, wg_var, &[c1]);
    let wy = b.load(builtin_ty, wy_p);
    let lx_p = b.access_chain(in_scalar_ptr, lid_var, &[c0]);
    let lx = b.load(builtin_ty, lx_p);
    let ly_p = b.access_chain(in_scalar_ptr, lid_var, &[c1]);
    let ly = b.load(builtin_ty, ly_p);
    let (wx, wy) = if target == Target::Kernel {
        (b.uconvert(u32t, wx), b.uconvert(u32t, wy))
    } else {
        (wx, wy)
    };
    let (lx, ly) = if target == Target::Kernel {
        (b.uconvert(u32t, lx), b.uconvert(u32t, ly))
    } else {
        (lx, ly)
    };
    let (m, k, n) = if target == Target::Kernel {
        (args[3], args[4], args[5])
    } else {
        let (_, pc_u32_ptr) = pc.expect("push constant");
        let pc_var = pc_var.expect("pc variable");
        let m_p = b.access_chain(pc_u32_ptr, pc_var, &[c0]);
        let m = b.load(u32t, m_p);
        let k_p = b.access_chain(pc_u32_ptr, pc_var, &[c1]);
        let k = b.load(u32t, k_p);
        let n_p = b.access_chain(pc_u32_ptr, pc_var, &[c2]);
        let n = b.load(u32t, n_p);
        (m, k, n)
    };
    let col0 = b.imul(u32t, wx, c_tile);
    let row0 = b.imul(u32t, wy, c_tile);
    // スレッドの出力は行 {ly, ly+16}、列 {lx, lx+16}（タイル内）。
    // 隣接スレッドが隣接列を読み書きするので、グローバル/共有メモリ上で連続になる。
    let ly_h = b.iadd(u32t, ly, c_l);
    let lx_h = b.iadd(u32t, lx, c_l);
    let rows = [b.iadd(u32t, row0, ly), b.iadd(u32t, row0, ly_h)];
    let cols = [b.iadd(u32t, col0, lx), b.iadd(u32t, col0, lx_h)];
    let row_ok = [b.ult(boolean, rows[0], m), b.ult(boolean, rows[1], m)];
    let col_ok = [b.ult(boolean, cols[0], n), b.ult(boolean, cols[1], n)];
    let row_k = [b.imul(u32t, rows[0], k), b.imul(u32t, rows[1], k)];
    // 共有メモリのスロット（計算用）。A[(ly + 16h) * BK + j]、B[j * TILE + lx + 16w]。
    let ly_bk = b.imul(u32t, ly, c_bk);
    let ly_h_bk = b.imul(u32t, ly_h, c_bk);
    b.branch(header);

    b.place_label(header);
    let kb = b.phi(u32t, &[(c0, entry), (kb_next, cont)]);
    let sums: [Id; 4] =
        std::array::from_fn(|i| b.phi(f32t, &[(zero_f, entry), (sum_next[i], cont)]));
    let more = b.ult(boolean, kb, k);
    b.loop_merge(after, cont);
    b.branch_conditional(more, loop_body, after);

    // body: A[TILE,BK] と B[BK,TILE] を共有メモリへ。範囲外は index 0 を読んで 0 に置換。
    b.place_label(loop_body);
    let stage = |b: &mut SpirvBuilder, buf: Id, tile: Id, ok: Id, idx: Id, slot: Id| {
        let safe = b.select(u32t, ok, idx, c0);
        let p = elem(b, buf, safe);
        let raw = b.load(f32t, p);
        let v = b.select(f32t, ok, raw, zero_f);
        let sp = b.access_chain(tile_f32_ptr, tile, &[slot]);
        b.store(sp, v);
    };
    match bk {
        8 => {
            let c_neg8 = b.const_u32(0u32.wrapping_sub(8));
            // A: 1 要素/スレッド。lx<8 は行 ly、lx>=8 は行 ly+16。
            let small = b.ult(boolean, lx, c8);
            let a_row_off = b.select(u32t, small, c0, c_l);
            let a_row_local = b.iadd(u32t, ly, a_row_off);
            let a_row = b.iadd(u32t, row0, a_row_local);
            let a_sub = b.iadd(u32t, lx, c_neg8);
            let a_col_local = b.select(u32t, small, lx, a_sub);
            let a_col = b.iadd(u32t, kb, a_col_local);
            let a_row_ok = b.ult(boolean, a_row, m);
            let a_col_ok = b.ult(boolean, a_col, k);
            let a_ok = b.logical_and(boolean, a_row_ok, a_col_ok);
            let a_rk = b.imul(u32t, a_row, k);
            let a_idx = b.iadd(u32t, a_rk, a_col);
            let a_rs = b.imul(u32t, a_row_local, c_bk);
            let a_slot = b.iadd(u32t, a_rs, a_col_local);
            stage(&mut b, buf_a, tile_a, a_ok, a_idx, a_slot);

            // B: 1 要素/スレッド。ly<8 は列 lx、ly>=8 は列 lx+16。
            let small_y = b.ult(boolean, ly, c8);
            let b_sub = b.iadd(u32t, ly, c_neg8);
            let b_row_local = b.select(u32t, small_y, ly, b_sub);
            let b_col_off = b.select(u32t, small_y, c0, c_l);
            let b_col_local = b.iadd(u32t, lx, b_col_off);
            let b_row_abs = b.iadd(u32t, kb, b_row_local);
            let b_col_abs = b.iadd(u32t, col0, b_col_local);
            let b_row_ok = b.ult(boolean, b_row_abs, k);
            let b_col_ok = b.ult(boolean, b_col_abs, n);
            let b_ok = b.logical_and(boolean, b_row_ok, b_col_ok);
            let b_rn = b.imul(u32t, b_row_abs, n);
            let b_idx = b.iadd(u32t, b_rn, b_col_abs);
            let b_rs = b.imul(u32t, b_row_local, c_tile);
            let b_slot = b.iadd(u32t, b_rs, b_col_local);
            stage(&mut b, buf_b, tile_b, b_ok, b_idx, b_slot);
        }
        16 => {
            let a_slot = [b.iadd(u32t, ly_bk, lx), b.iadd(u32t, ly_h_bk, lx)];
            let a_col = b.iadd(u32t, kb, lx);
            let a_col_ok = b.ult(boolean, a_col, k);
            for h in 0..2 {
                let ok = b.logical_and(boolean, row_ok[h], a_col_ok);
                let idx = b.iadd(u32t, row_k[h], a_col);
                stage(&mut b, buf_a, tile_a, ok, idx, a_slot[h]);
            }
            let ly_tile = b.imul(u32t, ly, c_tile);
            let b_slot = [b.iadd(u32t, ly_tile, lx), b.iadd(u32t, ly_tile, lx_h)];
            let b_row = b.iadd(u32t, kb, ly);
            let b_row_ok = b.ult(boolean, b_row, k);
            let b_rn = b.imul(u32t, b_row, n);
            for h in 0..2 {
                let ok = b.logical_and(boolean, b_row_ok, col_ok[h]);
                let idx = b.iadd(u32t, b_rn, cols[h]);
                stage(&mut b, buf_b, tile_b, ok, idx, b_slot[h]);
            }
        }
        32 => {
            let lx_pair = [lx, lx_h];
            let ly_pair = [ly, ly_h];
            for h in 0..2 {
                for w in 0..2 {
                    let a_col = b.iadd(u32t, kb, lx_pair[w]);
                    let a_col_ok = b.ult(boolean, a_col, k);
                    let ok = b.logical_and(boolean, row_ok[h], a_col_ok);
                    let a_rk = b.imul(u32t, ly_pair[h], c_bk);
                    let a_slot = b.iadd(u32t, a_rk, lx_pair[w]);
                    let idx = b.iadd(u32t, row_k[h], a_col);
                    stage(&mut b, buf_a, tile_a, ok, idx, a_slot);

                    let b_row = b.iadd(u32t, kb, ly_pair[h]);
                    let b_row_ok = b.ult(boolean, b_row, k);
                    let ok = b.logical_and(boolean, b_row_ok, col_ok[w]);
                    let b_rn = b.imul(u32t, b_row, n);
                    let idx = b.iadd(u32t, b_rn, cols[w]);
                    let b_rs = b.imul(u32t, ly_pair[h], c_tile);
                    let b_slot = b.iadd(u32t, b_rs, lx_pair[w]);
                    stage(&mut b, buf_b, tile_b, ok, idx, b_slot);
                }
            }
        }
        _ => unreachable!("matmul32: unsupported BK"),
    }
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);

    // 内側 16 回を 2x2 アキュムレータへ完全展開（k 昇順）。
    let mut acc = sums;
    for j in 0..bk {
        let cj = b.const_u32(j);
        let cjt = b.const_u32(j * TILE);
        let a_off = [b.iadd(u32t, ly_bk, cj), b.iadd(u32t, ly_h_bk, cj)];
        let b_off = [b.iadd(u32t, cjt, lx), b.iadd(u32t, cjt, lx_h)];
        let av: [Id; 2] = std::array::from_fn(|h| {
            let p = b.access_chain(tile_f32_ptr, tile_a, &[a_off[h]]);
            b.load(f32t, p)
        });
        let bv: [Id; 2] = std::array::from_fn(|w| {
            let p = b.access_chain(tile_f32_ptr, tile_b, &[b_off[w]]);
            b.load(f32t, p)
        });
        for (h, &a_val) in av.iter().enumerate() {
            for (w, &b_val) in bv.iter().enumerate() {
                let i = h * 2 + w;
                let prod = b.fmul(f32t, a_val, b_val);
                if j + 1 == bk {
                    b.fadd_into(sum_next[i], f32t, acc[i], prod);
                    acc[i] = sum_next[i];
                } else {
                    acc[i] = b.fadd(f32t, acc[i], prod);
                }
            }
        }
    }
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    b.branch(cont);

    b.place_label(cont);
    b.iadd_into(kb_next, u32t, kb, c_bk);
    b.branch(header);

    // after: 範囲内の出力だけ書く（4 つそれぞれ条件分岐）。
    b.place_label(after);
    for h in 0..2 {
        for w in 0..2 {
            let store_l = b.new_label();
            let merge_l = b.new_label();
            let in_range = b.logical_and(boolean, row_ok[h], col_ok[w]);
            b.selection_merge(merge_l);
            b.branch_conditional(in_range, store_l, merge_l);
            b.place_label(store_l);
            let row_n = b.imul(u32t, rows[h], n);
            let c_idx = b.iadd(u32t, row_n, cols[w]);
            let c_p = elem(&mut b, buf_c, c_idx);
            let mut value = sums[h * 2 + w];
            if let Some(bias) = buf_bias {
                // 列ごとに bias[col] を読み、max(sum + bias, 0)（NaN は 0）。
                let bp = elem(&mut b, bias, cols[w]);
                let bv = b.load(f32t, bp);
                let biased = b.fadd(f32t, value, bv);
                let pos = b.ford_greater_than(boolean, biased, zero_f);
                value = b.select(f32t, pos, biased, zero_f);
            }
            b.store(c_p, value);
            b.branch(merge_l);
            b.place_label(merge_l);
        }
    }
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[wg_var, lid_var]);
    b.execution_mode_local_size(main, L, L, 1);
    b.finish()
}

/// 32x32 出力タイル版の行列積。契約（binding 0/1/2、push constant `{m,k,n}`、結果）は
/// [`matmul_f32`] と同じ。`LocalSize = 16, 16, 1`、各スレッドが 2x2 出力、`BK = 16`。
/// ディスパッチは `(ceil(n/32), ceil(m/32), 1)`。
pub fn matmul_f32_tile32() -> Vec<u32> {
    build_matmul32()
}

/// `BK = 8` の 32x32 タイル版行列積。共有メモリは半分になるが、k ループの回数が増える。
pub fn matmul_f32_tile32_bk8() -> Vec<u32> {
    build_matmul32_impl(false, Target::Shader, 8)
}

/// `BK = 32` の 32x32 タイル版行列積。共有メモリは 8 KiB。
pub fn matmul_f32_tile32_bk32() -> Vec<u32> {
    build_matmul32_impl(false, Target::Shader, 32)
}

/// Level Zero 用の 32x32 タイル版行列積。数式・タイル構成は [`matmul_f32_tile32`] と同じ。
///
/// カーネル引数は `(A, B, C, uint m, uint k, uint n)` の 6 つ
/// （A/B/C は `CrossWorkgroup` の `float` バッファ）。
/// `LocalSize = 16, 16, 1`、ディスパッチは `(ceil(n/32), ceil(m/32), 1)`。
pub fn matmul_f32_kernel() -> Vec<u32> {
    build_matmul32_impl(false, Target::Kernel, MATMUL32_BK)
}

/// 融合カーネル `C[M,N] = relu(A[M,K] * B[K,N] + bias[N])`。32x32 タイル版と同じ構造。
///
/// - DescriptorSet 0: binding 0 = A、1 = B、2 = bias（長さ N）、3 = C。
/// - Push constant `{ uint m; uint k; uint n; }`、`LocalSize = 16, 16, 1`、
///   ディスパッチは `(ceil(n/32), ceil(m/32), 1)`。
/// - 範囲内の出力だけ `max(sum + bias[col], 0)` を書く（NaN は 0）。
pub fn matmul_bias_relu_f32() -> Vec<u32> {
    build_matmul32_impl(true, Target::Shader, MATMUL32_BK)
}

/// 行優先 f32 の行列積 `C[M,N] = A[M,K] * B[K,N]`（16x16 タイル・1 出力/スレッドの基準実装）。
///
/// バックエンドは [`matmul_f32_tile32`] を使う（Arc A750 で同等以上、512³ で約 15% 高速）。
/// こちらは比較・回帰用の参照カーネルとして残している。
//////
/// - DescriptorSet 0: binding 0 = A、1 = B、2 = C（std430 の `float` 配列）。
/// - Push constant `{ uint m; uint k; uint n; }`（offset 0 / 4 / 8、size 12）。
/// - `LocalSize = 16, 16, 1`。`GlobalInvocationId.x` = 列、`.y` = 行。
///   ディスパッチは `(ceil(n/16), ceil(m/16), 1)`。
/// - `row < m && col < n` のときだけ `C[row*N + col] = Σ_k A[row*K + k] * B[k*N + col]`
///   を書く。16x16 の A/B タイルを Workgroup 共有メモリへ読み込み、
///   `OpControlBarrier` で同期しながら k 方向に 16 ずつ積和する（k 昇順）。
///   m/k/n が 16 の倍数でない端数は、共有メモリへ 0 を詰めて扱う。
pub fn matmul_f32() -> Vec<u32> {
    build_matmul()
}

/// `out[i] = a[i] + b[i]`（binding 0/1/2、push constant `{ uint count; }`）。
pub fn elementwise_add() -> Vec<u32> {
    build(Kind::Add, Target::Shader)
}

/// `out[i] = max(a[i] + b[i], 0)`（binding 0/1/2、push constant `{ uint count; }`）。
///
/// 残差 + 活性化を 1 カーネルに融合する。NaN は 0。
pub fn elementwise_add_relu() -> Vec<u32> {
    build(Kind::AddRelu, Target::Shader)
}

/// `out[i..i+4] += ...` を `vec4` 単位で行う要素加算。
///
/// 契約は [`elementwise_add`] と同じだが、`count` は `float` ではなく
/// **vec4 の個数**（`len / 4`）。`ArrayStride = 16`、binding 0/1/2。
/// 長さが 4 の倍数でない入力には使えない。
pub fn elementwise_add_vec4() -> Vec<u32> {
    let mut b = SpirvBuilder::new(VERSION_1_3);

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let vec4 = b.type_vec4();
    let fn_void = b.type_function(void, &[]);

    let rt_array = b.type_runtime_array(vec4);
    b.decorate_array_stride(rt_array, 16);
    let sb_struct = b.type_struct(&[rt_array]);
    b.decorate_block(sb_struct);
    b.decorate_member_offset(sb_struct, 0, 0);
    let sb_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_struct);
    let sb_vec4_ptr = b.type_pointer(StorageClass::StorageBuffer, vec4);

    let pc_struct = b.type_struct(&[u32t]);
    b.decorate_block(pc_struct);
    b.decorate_member_offset(pc_struct, 0, 0);
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);

    let uvec3 = b.type_vector(u32t, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    let c0 = b.const_u32(0);
    let gid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(gid_var, BuiltIn::GlobalInvocationId);
    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);
    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_a = buffer(&mut b, 0);
    let buf_b = buffer(&mut b, 1);
    let buf_out = buffer(&mut b, 2);

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let then_l = b.new_label();
    let merge_l = b.new_label();

    b.place_label(entry);
    let gid_p = b.access_chain(gid_u32_ptr, gid_var, &[c0]);
    let gid = b.load(u32t, gid_p);
    let count_p = b.access_chain(pc_u32_ptr, pc_var, &[c0]);
    let count = b.load(u32t, count_p);
    let in_range = b.ult(boolean, gid, count);
    b.selection_merge(merge_l);
    b.branch_conditional(in_range, then_l, merge_l);

    b.place_label(then_l);
    let a_p = b.access_chain(sb_vec4_ptr, buf_a, &[c0, gid]);
    let a = b.load(vec4, a_p);
    let b_p = b.access_chain(sb_vec4_ptr, buf_b, &[c0, gid]);
    let bv = b.load(vec4, b_p);
    let sum = b.fadd(vec4, a, bv);
    let out_p = b.access_chain(sb_vec4_ptr, buf_out, &[c0, gid]);
    b.store(out_p, sum);
    b.branch(merge_l);

    b.place_label(merge_l);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[gid_var]);
    b.execution_mode_local_size(main, LOCAL_SIZE_X, 1, 1);
    b.finish()
}

/// Level Zero 用の `out[i] = a[i] + b[i]`。
///
/// カーネル引数は `(A, B, Out, uint count)` の 4 つ（A/B/Out は
/// `CrossWorkgroup` の `float` バッファ）。`LocalSize = 64, 1, 1`。
pub fn elementwise_add_kernel() -> Vec<u32> {
    build(Kind::Add, Target::Kernel)
}

/// Level Zero 用の `out[i] = a[i] * b[i]`。引数は [`elementwise_add_kernel`] と同じ。
pub fn elementwise_mul_kernel() -> Vec<u32> {
    build(Kind::Mul, Target::Kernel)
}

/// Level Zero 用の `out[i] = max(a[i], 0)`。引数は `(A, Out, uint count)`。
pub fn relu_kernel() -> Vec<u32> {
    build(Kind::Relu, Target::Kernel)
}

/// Level Zero 用の `out[i] = a[i] * factor`。引数は `(A, Out, uint count, float factor)`。
pub fn scale_kernel() -> Vec<u32> {
    build(Kind::Scale, Target::Kernel)
}

/// `out[i] = a[i] * b[i]`（binding 0/1/2、push constant `{ uint count; }`）。
pub fn elementwise_mul() -> Vec<u32> {
    build(Kind::Mul, Target::Shader)
}

/// `out[i] = a[i] > 0 ? a[i] : 0`（binding 0/2、push constant `{ uint count; }`）。
///
/// NaN は 0 になる（`f32::max(x, 0.0)` と同じ）。
pub fn relu() -> Vec<u32> {
    build(Kind::Relu, Target::Shader)
}

/// `out[i] = a[i] * factor`（binding 0/2、push constant `{ uint count; float factor; }`、
/// offset 0 / 4）。
pub fn scale() -> Vec<u32> {
    build(Kind::Scale, Target::Shader)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::{encode_string, MAGIC, VERSION_1_3};
    use std::collections::HashSet;

    type Inst = (u32, Vec<u32>);

    fn all() -> [(&'static str, Vec<u32>); 4] {
        [
            ("add", elementwise_add()),
            ("mul", elementwise_mul()),
            ("relu", relu()),
            ("scale", scale()),
        ]
    }

    /// ヘッダ後の命令列を (opcode, operands) に分解する。語数の整合も検証する。
    fn parse(words: &[u32]) -> Vec<Inst> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let count = (words[i] >> 16) as usize;
            let opcode = words[i] & 0xFFFF;
            assert!(count >= 1, "zero word count");
            assert!(i + count <= words.len(), "instruction overruns module");
            out.push((opcode, words[i + 1..i + count].to_vec()));
            i += count;
        }
        assert_eq!(i, words.len(), "word counts must sum to module length");
        out
    }

    /// (結果型の有無, 結果 ID) を返す。結果を持たない命令は None。
    fn result_id(op: u32, operands: &[u32]) -> Option<u32> {
        match op {
            // 型・ラベル・関数などの結果型なし
            19..=23 | 28..=30 | 32 | 33 | 248 => Some(operands[0]),
            // 結果型 + 結果 ID
            43 | 54 | 55 | 59 | 61 | 65 | 67 | 113 | 128 | 129 | 130 | 131 | 132 | 133 | 134
            | 136 | 137 | 167 | 169 | 176 | 186 | 245 => Some(operands[1]),
            _ => None,
        }
    }

    fn decorations(insts: &[Inst], decoration: u32) -> Vec<(u32, u32)> {
        insts
            .iter()
            .filter(|(op, o)| *op == 71 && o[1] == decoration)
            .map(|(_, o)| (o[0], o[2]))
            .collect()
    }

    #[test]
    fn header_and_structure() {
        for (name, w) in all() {
            assert_eq!(w[0], MAGIC, "{name}");
            assert_eq!(w[1], VERSION_1_3, "{name}");
            assert_eq!(w[4], 0, "{name}: schema");
            let insts = parse(&w);
            let max = insts
                .iter()
                .filter_map(|(op, o)| result_id(*op, o))
                .max()
                .unwrap();
            assert!(w[3] > max, "{name}: bound");
            assert_eq!(w[3], max + 1, "{name}: bound is tight");
        }
    }

    #[test]
    fn entry_point_and_local_size() {
        for (name, w) in all() {
            let insts = parse(&w);
            let eps: Vec<_> = insts.iter().filter(|(op, _)| *op == 15).collect();
            assert_eq!(eps.len(), 1, "{name}");
            let o = &eps[0].1;
            assert_eq!(o[0], 5, "{name}: GLCompute");
            let expected = encode_string("main");
            assert_eq!(&o[2..2 + expected.len()], expected.as_slice(), "{name}");
            assert_eq!(
                o.len(),
                2 + expected.len() + 1,
                "{name}: interface is GlobalInvocationId only"
            );
            let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
            assert_eq!(modes.len(), 1, "{name}");
            assert_eq!(modes[0].1, vec![o[1], 17, 64, 1, 1], "{name}");
        }
    }

    #[test]
    fn descriptor_bindings_match_contract() {
        let bindings = |w: &[u32]| {
            let insts = parse(w);
            let sets = decorations(&insts, 34);
            let mut b = decorations(&insts, 33);
            assert!(sets.iter().all(|(_, s)| *s == 0));
            assert_eq!(sets.len(), b.len());
            b.sort_by_key(|&(_, n)| n);
            b.iter().map(|&(_, n)| n).collect::<Vec<_>>()
        };
        assert_eq!(bindings(&elementwise_add()), vec![0, 1, 2]);
        assert_eq!(bindings(&elementwise_mul()), vec![0, 1, 2]);
        assert_eq!(bindings(&elementwise_add_relu()), vec![0, 1, 2]);
        assert_eq!(bindings(&relu()), vec![0, 2]);
        assert_eq!(bindings(&scale()), vec![0, 2]);
    }

    #[test]
    fn push_constant_layout() {
        let offsets = |w: &[u32]| -> Vec<(u32, u32)> {
            let mut v: Vec<(u32, u32)> = parse(w)
                .iter()
                .filter(|(op, o)| *op == 72 && o[2] == 35)
                .map(|(_, o)| (o[1], o[3]))
                .collect();
            v.sort_unstable();
            v
        };
        // storage buffer struct の member 0 offset 0 は共通。push constant 側を確認する。
        assert_eq!(offsets(&scale()), vec![(0, 0), (0, 0), (1, 4)]);
        assert_eq!(offsets(&relu()), vec![(0, 0), (0, 0)]);
        // push constant 変数が 1 つだけ存在する。
        for (name, w) in all() {
            let n = parse(&w)
                .iter()
                .filter(|(op, o)| *op == 59 && o[2] == 9)
                .count();
            assert_eq!(n, 1, "{name}");
        }
    }

    #[test]
    fn result_ids_are_unique() {
        for (name, w) in all() {
            let mut seen = HashSet::new();
            for (op, o) in parse(&w) {
                if let Some(id) = result_id(op, &o) {
                    assert!(id != 0, "{name}");
                    assert!(seen.insert(id), "{name}: duplicate id {id}");
                }
            }
        }
    }

    #[test]
    fn only_contract_opcodes_are_emitted() {
        let allowed: HashSet<u32> = [
            14, 15, 16, 17, 19, 20, 21, 22, 23, 29, 30, 32, 33, 43, 54, 56, 59, 61, 62, 65, 71, 72,
            129, 133, 169, 176, 186, 247, 248, 249, 250, 253,
        ]
        .into();
        for (name, w) in all() {
            for (op, _) in parse(&w) {
                assert!(allowed.contains(&op), "{name}: unexpected opcode {op}");
            }
        }
    }

    #[test]
    fn output_is_deterministic() {
        assert_eq!(elementwise_add(), elementwise_add());
        assert_eq!(elementwise_mul(), elementwise_mul());
        assert_eq!(relu(), relu());
        assert_eq!(scale(), scale());
        assert_ne!(elementwise_add(), elementwise_mul());
    }

    #[test]
    fn matmul_structure_matches_contract() {
        let w = matmul_f32();
        assert_eq!(w[0], MAGIC);
        assert_eq!(w[1], VERSION_1_3);
        let insts = parse(&w);

        // bound が緊密で、結果 ID が重複しない。
        let mut seen = HashSet::new();
        for (op, o) in &insts {
            if let Some(id) = result_id(*op, o) {
                assert!(id != 0 && seen.insert(id), "duplicate id {id}");
            }
        }
        assert_eq!(w[3], seen.iter().max().unwrap() + 1);

        // エントリポイントと LocalSize。
        let eps: Vec<_> = insts.iter().filter(|(op, _)| *op == 15).collect();
        assert_eq!(eps.len(), 1);
        assert_eq!(eps[0].1[0], 5);
        let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
        assert_eq!(modes.len(), 1);
        assert_eq!(
            modes[0].1,
            vec![eps[0].1[1], 17, MATMUL_LOCAL_X, MATMUL_LOCAL_Y, 1]
        );
        assert_eq!((MATMUL_LOCAL_X, MATMUL_LOCAL_Y), (16, 16));

        // binding 0/1/2、set 0。
        let sets = decorations(&insts, 34);
        let mut binds = decorations(&insts, 33);
        assert!(sets.iter().all(|(_, s)| *s == 0));
        assert_eq!(sets.len(), 3);
        binds.sort_by_key(|&(_, n)| n);
        assert_eq!(
            binds.iter().map(|&(_, n)| n).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        // push constant: member 0/1/2 が offset 0/4/8。
        let mut offs: Vec<(u32, u32)> = insts
            .iter()
            .filter(|(op, o)| *op == 72 && o[2] == 35)
            .map(|(_, o)| (o[1], o[3]))
            .collect();
        offs.sort_unstable();
        assert_eq!(offs, vec![(0, 0), (0, 0), (1, 4), (2, 8)]);
        let pcs = insts
            .iter()
            .filter(|(op, o)| *op == 59 && o[2] == 9)
            .count();
        assert_eq!(pcs, 1);

        // ループ構造: OpLoopMerge 1 つ、OpPhi 2 つ（i と sum）。
        assert_eq!(insts.iter().filter(|(op, _)| *op == 246).count(), 1);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 245).count(), 2);

        // 許可された opcode のみ。
        let allowed: HashSet<u32> = [
            14, 15, 16, 17, 19, 20, 21, 22, 23, 28, 29, 30, 32, 33, 43, 54, 56, 59, 61, 62, 65, 71,
            72, 128, 129, 132, 133, 167, 169, 176, 224, 245, 246, 247, 248, 249, 250, 253,
        ]
        .into();
        for (op, _) in &insts {
            assert!(allowed.contains(op), "unexpected opcode {op}");
        }
    }

    #[test]
    fn matmul32_structure() {
        let w = matmul_f32_tile32();
        assert_eq!(w[0], MAGIC);
        let insts = parse(&w);
        let mut seen = HashSet::new();
        for (op, o) in &insts {
            if let Some(id) = result_id(*op, o) {
                assert!(id != 0 && seen.insert(id), "duplicate id {id}");
            }
        }
        assert_eq!(w[3], seen.iter().max().unwrap() + 1);
        let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
        assert_eq!(modes.len(), 1);
        assert_eq!(modes[0].1[1..], [17, MATMUL32_LOCAL, MATMUL32_LOCAL, 1]);
        let mut binds = decorations(&insts, 33);
        binds.sort_by_key(|&(_, n)| n);
        assert_eq!(
            binds.iter().map(|&(_, n)| n).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        // ループ 1 つ、Phi は kb + 4 アキュムレータ、バリア 2 つ。
        assert_eq!(insts.iter().filter(|(op, _)| *op == 246).count(), 1);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 245).count(), 5);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 224).count(), 2);
        assert_eq!(matmul_f32_tile32(), matmul_f32_tile32());
    }

    #[test]
    fn matmul32_bk_variants() {
        let variants = [
            ("bk8", matmul_f32_tile32_bk8()),
            ("bk16", matmul_f32_tile32()),
            ("bk32", matmul_f32_tile32_bk32()),
        ];
        for (name, w) in &variants {
            assert_eq!(w[0], MAGIC, "{name}");
            let insts = parse(w);
            let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
            assert_eq!(modes.len(), 1, "{name}");
            assert_eq!(
                modes[0].1[1..],
                [17, MATMUL32_LOCAL, MATMUL32_LOCAL, 1],
                "{name}"
            );
            let mut binds = decorations(&insts, 33);
            binds.sort_by_key(|&(_, n)| n);
            assert_eq!(
                binds.iter().map(|&(_, n)| n).collect::<Vec<_>>(),
                vec![0, 1, 2],
                "{name}"
            );
            assert_eq!(insts.iter().filter(|(op, _)| *op == 246).count(), 1);
            assert_eq!(insts.iter().filter(|(op, _)| *op == 245).count(), 5);
        }
        assert_ne!(variants[0].1, variants[1].1);
        assert_ne!(variants[1].1, variants[2].1);
        assert_ne!(variants[0].1, variants[2].1);
        assert_eq!(matmul_f32_tile32_bk8(), matmul_f32_tile32_bk8());
        assert_eq!(matmul_f32_tile32_bk32(), matmul_f32_tile32_bk32());
    }

    #[test]
    fn matmul_bias_relu_structure() {
        let w = matmul_bias_relu_f32();
        assert_eq!(w[0], MAGIC);
        let insts = parse(&w);
        let mut seen = HashSet::new();
        for (op, o) in &insts {
            if let Some(id) = result_id(*op, o) {
                assert!(id != 0 && seen.insert(id), "duplicate id {id}");
            }
        }
        assert_eq!(w[3], seen.iter().max().unwrap() + 1);
        let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
        assert_eq!(modes.len(), 1);
        assert_eq!(modes[0].1[1..], [17, MATMUL32_LOCAL, MATMUL32_LOCAL, 1]);
        let sets = decorations(&insts, 34);
        let mut binds = decorations(&insts, 33);
        assert!(sets.iter().all(|(_, s)| *s == 0));
        assert_eq!(sets.len(), 4);
        binds.sort_by_key(|&(_, n)| n);
        assert_eq!(
            binds.iter().map(|&(_, n)| n).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        let mut offs: Vec<(u32, u32)> = insts
            .iter()
            .filter(|(op, o)| *op == 72 && o[2] == 35)
            .map(|(_, o)| (o[1], o[3]))
            .collect();
        offs.sort_unstable();
        assert_eq!(offs, vec![(0, 0), (0, 0), (1, 4), (2, 8)]);
        assert_eq!(
            insts
                .iter()
                .filter(|(op, o)| *op == 59 && o[2] == 9)
                .count(),
            1
        );
        assert_eq!(insts.iter().filter(|(op, _)| *op == 246).count(), 1);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 245).count(), 5);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 224).count(), 2);
        let allowed: HashSet<u32> = [
            14, 15, 16, 17, 19, 20, 21, 22, 23, 28, 29, 30, 32, 33, 43, 54, 56, 59, 61, 62, 65, 71,
            72, 128, 129, 132, 133, 167, 169, 176, 186, 224, 245, 246, 247, 248, 249, 250, 253,
        ]
        .into();
        for (op, _) in &insts {
            assert!(allowed.contains(op), "unexpected opcode {op}");
        }
        assert_eq!(matmul_bias_relu_f32(), matmul_bias_relu_f32());
        assert_ne!(matmul_bias_relu_f32(), matmul_f32_tile32());
    }

    #[test]
    fn add_relu_structure() {
        let w = elementwise_add_relu();
        assert_eq!(w[0], MAGIC);
        let insts = parse(&w);
        let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
        assert_eq!(modes[0].1[1..], [17, LOCAL_SIZE_X, 1, 1]);
        assert_eq!(elementwise_add_relu(), elementwise_add_relu());
        assert_ne!(elementwise_add_relu(), elementwise_add());
    }

    #[test]
    fn add_vec4_structure() {
        let w = elementwise_add_vec4();
        assert_eq!(w[0], MAGIC);
        assert_eq!(w[1], VERSION_1_3);
        let insts = parse(&w);
        let mut seen = HashSet::new();
        for (op, o) in &insts {
            if let Some(id) = result_id(*op, o) {
                assert!(id != 0 && seen.insert(id), "duplicate id {id}");
            }
        }
        assert_eq!(w[3], seen.iter().max().unwrap() + 1);

        let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
        assert_eq!(modes.len(), 1);
        assert_eq!(modes[0].1[1..], [17, LOCAL_SIZE_X, 1, 1]);

        let mut binds = decorations(&insts, 33);
        binds.sort_by_key(|&(_, n)| n);
        assert_eq!(
            binds.iter().map(|&(_, n)| n).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        // vec4 の runtime array は stride 16。
        assert!(insts
            .iter()
            .any(|(op, o)| *op == 71 && o[1] == 6 && o[2] == 16));
        assert_eq!(elementwise_add_vec4(), elementwise_add_vec4());
        assert_ne!(elementwise_add_vec4(), elementwise_add());
    }

    #[test]
    fn matmul_is_deterministic() {
        assert_eq!(matmul_f32(), matmul_f32());
        assert_ne!(matmul_f32(), elementwise_add());
    }

    /// Level Zero 向けカーネル（Kernel 実行モデル）の共通検査。
    #[test]
    fn level_zero_kernel_preamble() {
        let modules: [(&str, Vec<u32>, usize, [u32; 3]); 5] = [
            ("add", elementwise_add_kernel(), 4, [LOCAL_SIZE_X, 1, 1]),
            ("mul", elementwise_mul_kernel(), 4, [LOCAL_SIZE_X, 1, 1]),
            ("relu", relu_kernel(), 3, [LOCAL_SIZE_X, 1, 1]),
            ("scale", scale_kernel(), 4, [LOCAL_SIZE_X, 1, 1]),
            (
                "matmul",
                matmul_f32_kernel(),
                6,
                [MATMUL32_LOCAL, MATMUL32_LOCAL, 1],
            ),
        ];
        for (name, w, params, local) in modules {
            assert_eq!(w[0], MAGIC, "{name}");
            assert_eq!(w[1], VERSION_1_0, "{name}");
            let insts = parse(&w);

            // Addresses + Kernel capability、Physical64 / OpenCL メモリモデル。
            let caps: Vec<u32> = insts
                .iter()
                .filter(|(op, _)| *op == 17)
                .map(|(_, o)| o[0])
                .collect();
            assert_eq!(caps, vec![4, 6, 11], "{name}");
            let model: Vec<u32> = insts
                .iter()
                .filter(|(op, _)| *op == 14)
                .flat_map(|(_, o)| o.iter().copied())
                .collect();
            assert_eq!(model, vec![2, 2], "{name}");

            // 実行モデルは Kernel、インタフェースは Input 変数のみ。
            let eps: Vec<_> = insts.iter().filter(|(op, _)| *op == 15).collect();
            assert_eq!(eps.len(), 1, "{name}");
            assert_eq!(eps[0].1[0], 6, "{name}: execution model");
            let name_words = encode_string("main").len();
            let iface = &eps[0].1[2 + name_words..];
            let inputs: Vec<u32> = insts
                .iter()
                .filter(|(op, o)| *op == 59 && o[2] == 1)
                .map(|(_, o)| o[1])
                .collect();
            assert!(!iface.is_empty(), "{name}: empty interface");
            assert!(
                iface.iter().all(|id| inputs.contains(id)),
                "{name}: interface must be Input variables"
            );

            // 引数は OpFunctionParameter で、個数が契約どおり。
            let params_insts: Vec<_> = insts.iter().filter(|(op, _)| *op == 55).collect();
            assert_eq!(params_insts.len(), params, "{name}: kernel arguments");
            let f32_ty = insts
                .iter()
                .find(|(op, o)| *op == 22 && o[1] == 32)
                .map(|(_, o)| o[0])
                .expect("f32 type");
            let u32_ty = insts
                .iter()
                .find(|(op, o)| *op == 21 && o[1] == 32 && o[2] == 0)
                .map(|(_, o)| o[0])
                .expect("u32 type");
            let cw_f32_ptr = insts
                .iter()
                .find(|(op, o)| *op == 32 && o[1] == 5 && o[2] == f32_ty)
                .map(|(_, o)| o[0])
                .expect("CrossWorkgroup float pointer");
            let buffers = if name == "relu" || name == "scale" {
                2
            } else {
                3
            };
            for (i, (_, o)) in params_insts.iter().enumerate() {
                let expected = if i < buffers {
                    cw_f32_ptr
                } else if name == "scale" && i + 1 == params {
                    f32_ty
                } else {
                    u32_ty
                };
                assert_eq!(o[0], expected, "{name}: argument {i} type");
            }
            // バッファは struct ではなく float へのポインタ。
            assert!(
                !insts.iter().any(|(op, o)| *op == 71 && o[1] == 2),
                "{name}: Block decoration"
            );
            assert!(
                !insts.iter().any(|(op, _)| *op == 29),
                "{name}: runtime array"
            );

            // Push constant と descriptor set は使わない。
            assert!(
                !insts.iter().any(|(op, o)| *op == 59 && o[2] == 9),
                "{name}: push constant"
            );
            assert!(
                !insts.iter().any(|(op, o)| *op == 71 && o[1] == 34),
                "{name}: descriptor set"
            );
            // LocalSize は共通。
            let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
            assert_eq!(modes.len(), 1, "{name}");
            assert_eq!(
                modes[0].1[1..],
                [17, local[0], local[1], local[2]],
                "{name}"
            );

            // ID は一意で bound は緊密。
            let mut seen = HashSet::new();
            for (op, o) in &insts {
                if let Some(id) = result_id(*op, o) {
                    assert!(id != 0 && seen.insert(id), "{name}: duplicate id {id}");
                }
            }
            assert_eq!(w[3], seen.iter().max().unwrap() + 1, "{name}: bound");
        }
    }

    #[test]
    fn level_zero_kernels_are_deterministic() {
        assert_eq!(elementwise_add_kernel(), elementwise_add_kernel());
        assert_eq!(elementwise_mul_kernel(), elementwise_mul_kernel());
        assert_eq!(relu_kernel(), relu_kernel());
        assert_eq!(scale_kernel(), scale_kernel());
        assert_eq!(matmul_f32_kernel(), matmul_f32_kernel());
        assert_ne!(elementwise_add_kernel(), elementwise_add());
        assert_ne!(matmul_f32_kernel(), matmul_f32_tile32());
    }

    #[test]
    fn softmax_and_rms_norm_are_well_formed() {
        let s = softmax_f32();
        assert_eq!(s[0], MAGIC);
        assert_eq!(s[1], VERSION_1_3);
        assert_eq!(s, softmax_f32());
        let r = rms_norm_f32();
        assert_eq!(r[0], MAGIC);
        assert_eq!(r[1], VERSION_1_3);
        assert_eq!(r, rms_norm_f32());
        assert_ne!(s, r);
        // GLSL.std.450 の Exp / Sqrt（OpExtInst）を含む。
        for w in [&s, &r] {
            let instructions = parse(w);
            assert!(instructions.iter().any(|(op, _)| *op == 12));
        }
    }

    #[test]
    fn matmul_i8_is_well_formed_and_deterministic() {
        let w = matmul_i8_i32();
        assert_eq!(w[0], MAGIC);
        assert_eq!(w[1], VERSION_1_3);
        assert_eq!(w, matmul_i8_i32());
        let instructions = parse(&w);
        assert!(!instructions.is_empty());
        // 出力は i32（符号付き 32 ビット整数型）を使う。
        assert!(instructions
            .iter()
            .any(|(op, o)| *op == 21 && o.get(1) == Some(&32) && o.get(2) == Some(&1)));

        let w4 = matmul_i4_i32();
        assert_eq!(w4[0], MAGIC);
        assert_eq!(w4[1], VERSION_1_3);
        assert_eq!(w4, matmul_i4_i32());
        assert_ne!(w, w4);

        let t8 = matmul_i8_i32_tiled();
        assert_eq!(t8[0], MAGIC);
        assert_eq!(t8[1], VERSION_1_3);
        assert_eq!(t8, matmul_i8_i32_tiled());
        assert_ne!(t8, w);
        let t4 = matmul_i4_i32_tiled();
        assert_eq!(t4, matmul_i4_i32_tiled());
        assert_ne!(t4, w4);
        assert_ne!(t8, t4);
        // 共有メモリ（Workgroup の i32 配列）を使う。
        for w in [&t8, &t4] {
            let instructions = parse(w);
            assert!(instructions
                .iter()
                .any(|(op, o)| *op == 59 && o.contains(&4)));
        }
    }

    /// Vulkan バックエンドがパイプライン化する全シェーダ。
    fn all_shader() -> [(&'static str, Vec<u32>); 11] {
        [
            ("elementwise_add", elementwise_add()),
            ("elementwise_add_relu", elementwise_add_relu()),
            ("elementwise_add_vec4", elementwise_add_vec4()),
            ("matmul_f32_tile32", matmul_f32_tile32()),
            ("matmul_f32_tile32_bk8", matmul_f32_tile32_bk8()),
            ("matmul_f32_tile32_bk32", matmul_f32_tile32_bk32()),
            ("matmul_bias_relu_f32", matmul_bias_relu_f32()),
            ("matmul_i8_i32_tiled", matmul_i8_i32_tiled()),
            ("matmul_i4_i32_tiled", matmul_i4_i32_tiled()),
            ("softmax_f32", softmax_f32()),
            ("rms_norm_f32", rms_norm_f32()),
        ]
    }

    /// OpPhi の各 incoming ブロックが、そのブロックの前任者であること。
    /// 前任でないブロックを書くと NVIDIA のコンパイラがクラッシュする
    /// （lavapipe や Intel は許容するため、単体テストで検出する）。
    #[test]
    fn phi_incoming_blocks_are_predecessors() {
        use std::collections::HashMap;
        for (name, w) in all_shader() {
            let insts = parse(&w);
            let mut succ: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut cur: Option<u32> = None;
            for (op, o) in &insts {
                match *op {
                    248 => cur = Some(o[0]),
                    249 => {
                        succ.entry(cur.expect("branch outside block"))
                            .or_default()
                            .push(o[0]);
                    }
                    250 => {
                        let e = succ
                            .entry(cur.expect("branch outside block"))
                            .or_default();
                        e.push(o[1]);
                        e.push(o[2]);
                    }
                    253 => {}
                    _ => {}
                }
            }
            let mut pred: HashMap<u32, Vec<u32>> = HashMap::new();
            for (from, tos) in &succ {
                for to in tos {
                    pred.entry(*to).or_default().push(*from);
                }
            }
            let mut cur2: Option<u32> = None;
            for (op, o) in &insts {
                match *op {
                    248 => cur2 = Some(o[0]),
                    245 => {
                        let here = cur2.expect("phi outside block");
                        let ps = pred.get(&here).cloned().unwrap_or_default();
                        for pair in o[2..].chunks_exact(2) {
                            assert!(
                                ps.contains(&pair[1]),
                                "{name}: phi incoming block {} is not a predecessor of {here}",
                                pair[1]
                            );
                        }
                    }
                    _ => {}
                }
            }
            assert!(
                insts.iter().any(|(op, _)| *op == 15),
                "{name}: no entry point"
            );
        }
    }

    /// バックエンドが使う全シェーダの opcode が既知の集合に収まること。
    /// 未知の番号（OpISub と OpFSub の取り違えなど）を早期に検出する。
    #[test]
    fn shader_opcodes_are_known() {
        let allowed: HashSet<u32> = [
            11, 12, 14, 15, 16, 17, 19, 20, 21, 22, 23, 28, 29, 30, 32, 33, 43, 54, 56, 59,
            61, 62, 65, 71, 72, 112, 124, 128, 129, 131, 132, 133, 134, 136, 137, 167, 169,
            176, 186, 194, 195, 196, 199, 224, 245, 246, 247, 248, 249, 250, 253,
        ]
        .into();
        for (name, w) in all_shader() {
            for (op, _) in parse(&w) {
                assert!(allowed.contains(&op), "{name}: unexpected opcode {op}");
            }
        }
    }
}
